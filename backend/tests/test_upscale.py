from __future__ import annotations

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file

from app.config import settings
from app.jobs import JobManager
from app.main import app
from app.schemas import MAX_UPSCALE_SIDE, UpscaleRequest
from app.upscale import run_upscale, split_alpha, upscale_picture
from tests.test_jobs import wait_for_status
from tests.test_references import isolated_data, png


class PlainUpscaler:
    """Stands in for the model: doubles every pixel."""

    def __enter__(self) -> PlainUpscaler:
        return self

    def __exit__(self, *_error: object) -> None: ...

    def upscale(self, picture, _detail, on_progress):
        on_progress(1.0)
        return picture.repeat(2, axis=0).repeat(2, axis=1)


def without_model():
    return patch("app.models.kandinsky_sr.KandinskyUpscaler", PlainUpscaler)


@unittest.skipUnless(torch.cuda.is_available(), "tiles are joined on the GPU")
class TilingTests(unittest.TestCase):
    def test_tiles_cover_every_side_with_weights_that_add_up_to_one(self) -> None:
        from app.models.kandinsky_sr import TOKEN, VAE_TILE, tile_starts, tile_weights

        for length in (496, 1024, 1040, 1664, 2432, 3008, 8192):
            starts, size = tile_starts(length)
            self.assertLessEqual(size, VAE_TILE)
            self.assertEqual((starts[0], starts[-1] + size), (0, length))
            self.assertTrue(all(start % TOKEN == 0 for start in starts))
            total = torch.zeros(length, device="cuda")
            for start, weight in zip(starts, tile_weights(starts, size, length), strict=True):
                self.assertTrue(bool(weight.isfinite().all()))
                total[start:start + size] += weight
            torch.testing.assert_close(total, torch.ones_like(total), atol=1e-5, rtol=0)

    def test_parts_equal_the_whole_enlarged_picture(self) -> None:
        from app.models.kandinsky_sr import Enlarged

        picture = np.random.default_rng(0).integers(0, 256, (301, 420, 3), dtype=np.uint8)
        enlarged = Enlarged(picture)
        self.assertEqual((enlarged.height, enlarged.width, enlarged.full_height, enlarged.full_width), (602, 840, 608, 848))
        whole = enlarged.part(slice(0, 608), slice(0, 848))
        for rows, columns in ((slice(0, 200), slice(0, 848)), (slice(161, 402), slice(320, 640)), (slice(577, 608), slice(800, 848))):
            torch.testing.assert_close(enlarged.part(rows, columns), whole[..., rows, columns], atol=1e-5, rtol=0)

    def test_a_large_picture_comes_through_a_neutral_model_without_seams(self) -> None:
        """Stubs for the VAE and the network that change nothing leave only the tiling and the colour step."""
        from app.models import kandinsky_sr

        class NeutralVae:
            config = SimpleNamespace(scaling_factor=1.0)

            def encode(self, pixels):
                blocks = F.avg_pool2d(pixels.float(), kandinsky_sr.LATENT).mean(1, keepdim=True).repeat(1, kandinsky_sr.LATENT_CHANNELS, 1, 1)
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: blocks))

            def decode(self, latent):
                return SimpleNamespace(sample=F.interpolate(latent[:, :3].float(), scale_factor=kandinsky_sr.LATENT, mode="nearest"))

        model = object.__new__(kandinsky_sr.KandinskyUpscaler)
        model.vae = NeutralVae()
        model._velocity = lambda latent, _level, _on_progress: torch.zeros_like(latent)
        ramp = np.linspace(20, 235, 700)[None, :, None] * np.ones((1330, 1, 3))
        progress: list[float] = []
        result = model.upscale(ramp.astype(np.uint8), 2, progress.append)
        self.assertEqual(result.shape, (2660, 1400, 3))
        expected = np.asarray(Image.fromarray(ramp.astype(np.uint8)).resize((1400, 2660), Image.Resampling.BILINEAR), dtype=int)
        self.assertLessEqual(int(np.abs(result - expected).max()), 6)
        # The picture is the same in every row, so any seam between bands would show here.
        self.assertLessEqual(int(np.ptp(result.astype(int), axis=0).max()), 4)
        self.assertEqual((progress, progress[-1]), (sorted(progress), 1.0))


@unittest.skipUnless(torch.cuda.is_available(), "the network runs on the GPU")
class NetworkTests(unittest.TestCase):
    def test_bands_give_what_the_whole_picture_gives(self) -> None:
        from app.models import kandinsky_sr

        torch.manual_seed(0)
        with torch.inference_mode(), torch.device("cuda"):
            block = kandinsky_sr.UpscaleBlock(2, 64)
            block.visual_modulation_table.normal_(0, 0.1)
            block.xattn_bias_table.normal_(0, 0.1)
            grid = kandinsky_sr.Grid.of(77, 35)
            start = torch.randn(77, 35, kandinsky_sr.MODEL_DIM)
            whole, banded = start.clone(), start.clone()
            block(whole, grid, 7)
            with patch.object(kandinsky_sr, "BAND_TOKENS", 35 * kandinsky_sr.CHUNK):
                self.assertEqual(len(grid.bands()), 5)
                block(banded, grid, 7)
        self.assertGreater(float((whole - start).abs().max()), 0.1)
        torch.testing.assert_close(banded, whole, atol=0.02, rtol=0)

    def test_every_patch_sees_a_full_window_inside_the_picture(self) -> None:
        from app.models.kandinsky_sr import WINDOW, attention_spans

        for length in (WINDOW, 40, 77):
            seen = []
            for span in attention_spans(length, "cpu"):
                self.assertTrue(0 <= span.low <= span.start and span.stop <= span.high <= length)
                self.assertTrue(bool((span.mask.sum(1) == WINDOW).all()))
                seen += range(span.start, span.stop)
            self.assertEqual(seen, list(range(length)))

    def test_colours_follow_the_reference_whatever_the_bands(self) -> None:
        from app.models.kandinsky_sr import Enlarged, with_colours_of

        torch.manual_seed(0)
        blocks = np.random.default_rng(0).integers(40, 200, (5, 6, 3), dtype=np.uint8).repeat(50, 0).repeat(50, 1)
        reference = Enlarged(blocks)
        target = reference.part(slice(0, reference.full_height), slice(0, reference.full_width))
        picture = (target * 0.6 + 0.3 + 0.02 * torch.randn_like(target)).clamp(0, 1)
        whole = with_colours_of(reference, [picture])
        self.assertEqual(whole.shape, (500, 600, 3))
        for size in (20, 77, 300):
            self.assertLessEqual(int(np.abs(whole.astype(int) - with_colours_of(reference, picture.split(size, dim=2))).max()), 1)
        off = (picture[0, :, :500, :600].mean((1, 2)) - target[0, :, :500, :600].mean((1, 2))).abs().max()
        restored = np.abs(whole.mean((0, 1)) / 255 - target[0, :, :500, :600].mean((1, 2)).cpu().numpy()).max()
        self.assertGreater(float(off), 0.05)
        self.assertLess(float(restored), 0.01)


class AlphaTests(unittest.TestCase):
    def test_an_opaque_picture_has_no_alpha(self) -> None:
        colours, alpha = split_alpha(Image.new("RGBA", (8, 8), (10, 20, 30, 255)))
        self.assertIsNone(alpha)
        self.assertEqual(colours.getpixel((3, 3)), (10, 20, 30))

    def test_colours_reach_past_a_cut_out_edge(self) -> None:
        picture = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        picture.paste((200, 100, 50, 255), (0, 0, 32, 64))
        colours, alpha = split_alpha(picture)
        self.assertEqual(alpha.getpixel((40, 30)), 0)
        self.assertEqual(colours.getpixel((31, 30)), (200, 100, 50))
        for channel, expected in zip(colours.getpixel((34, 30)), (200, 100, 50)):
            self.assertAlmostEqual(channel, expected, delta=6)


class UpscaleTests(unittest.TestCase):
    def test_small_and_transparent_pictures_keep_their_shape(self) -> None:
        picture = Image.new("RGBA", (90, 40), (0, 0, 0, 0))
        picture.paste((200, 100, 50, 255), (0, 0, 45, 40))
        with without_model():
            result = upscale_picture(picture, 2, MagicMock())
        self.assertEqual((result.size, result.mode), ((180, 80), "RGBA"))
        self.assertEqual(result.getpixel((20, 20)), (200, 100, 50, 255))
        self.assertEqual(result.getpixel((170, 20))[3], 0)

    def test_only_the_newest_result_is_kept(self) -> None:
        manager = JobManager()
        content = png(Image.new("RGB", (32, 32), "red"))
        try:
            with isolated_data(), without_model():
                for _ in range(2):
                    job = manager.submit("upscale", lambda control: run_upscale(UpscaleRequest(detail=2), content, control))
                    wait_for_status(manager, job.id, "completed")
                files = list(settings.upscale_dir.iterdir())
                self.assertEqual([manager.status(job.id).image_url], [f"/files/images/upscales/{file.name}" for file in files])
        finally:
            manager.shutdown()


class WeightsFileTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "weights are read through pinned memory")
    def test_one_module_takes_the_weights_of_each_block_in_turn(self) -> None:
        from app.models.kandinsky_sr import WeightsFile, stored_size

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.safetensors"
            blocks = {f"blocks.{index}.{name}": torch.full(shape, float(index), dtype=torch.bfloat16)
                      for index in range(4) for name, shape in (("weight", (3, 5)), ("bias", (3,)))}
            save_file(blocks, path)
            module = torch.nn.Linear(5, 3, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
            weights = WeightsFile(path, stored_size(module))
            try:
                for index in range(4):
                    weights.load(module, f"blocks.{index}.")
                    self.assertTrue(bool((module.weight == index).all() and (module.bias == index).all()))
                with self.assertRaises(ValueError):
                    weights.load(torch.nn.Linear(6, 3, device="cuda", dtype=torch.bfloat16), "blocks.0.")
            finally:
                weights.close()


class UpscaleApiTests(unittest.TestCase):
    def post(self, parameters: dict[str, object]):
        return TestClient(app).post("/api/upscale", files={"image": ("a.png", png(Image.new("RGB", (8, 8))), "image/png")},
                                    data={"parameters": json.dumps(parameters)})

    def test_detail_outside_the_range_is_refused(self) -> None:
        for parameters in ({"detail": 9}, {"detail": -1}, {}, {"detail": 2, "scale": 4}):
            self.assertEqual(self.post(parameters).status_code, 422)

    def test_a_device_without_cuda_is_refused_before_queueing(self) -> None:
        with patch("app.routes.upscale.can_upscale", return_value=False), patch("app.routes.upscale.jobs.submit") as submit:
            response = self.post({"detail": 2})
        self.assertEqual(response.status_code, 422)
        self.assertIn("NVIDIA", response.json()["detail"])
        submit.assert_not_called()

    def test_a_picture_past_the_largest_canvas_is_refused(self) -> None:
        content = BytesIO()
        Image.new("L", (MAX_UPSCALE_SIDE + 1, 1)).save(content, "PNG")
        with self.assertRaisesRegex(ValueError, "4096"):
            run_upscale(UpscaleRequest(detail=2), content.getvalue(), MagicMock())


if __name__ == "__main__":
    unittest.main()
