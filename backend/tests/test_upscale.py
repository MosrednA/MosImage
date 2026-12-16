from __future__ import annotations

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file

from app.config import settings
from app.jobs import JobManager
from app.main import app
from app.schemas import MAX_UPSCALE_SIDE, UpscaleRequest
from app.upscale import SCALE, SOURCE_TILE, run_upscale, split_alpha, tile_starts, tile_weights, upscale_picture
from tests.test_jobs import wait_for_status
from tests.test_references import isolated_data, png


class PlainUpscaler:
    """Stands in for the model: gives every enlarged tile back as it came."""

    def __enter__(self) -> PlainUpscaler:
        return self

    def __exit__(self, *_error: object) -> None: ...

    def upscale(self, tiles, _detail, on_progress):
        on_progress(1.0)
        return [tile.cpu() for tile in tiles]


def without_model():
    return patch("app.models.kandinsky_sr.KandinskyUpscaler", PlainUpscaler)


class TilingTests(unittest.TestCase):
    def test_tiles_cover_every_side_and_stay_inside(self) -> None:
        self.assertEqual(tile_starts(300), [0])
        self.assertEqual(tile_starts(512), [0])
        self.assertEqual(tile_starts(1024), [0, 384, 512])
        for length in (513, 896, 897, 1216, 4096):
            starts = tile_starts(length)
            self.assertEqual(starts[-1] + SOURCE_TILE, length)
            self.assertTrue(all(0 < later - earlier <= 384 for earlier, later in zip(starts, starts[1:])))

    def test_tile_weights_add_up_to_one_everywhere(self) -> None:
        for length in (512, 513, 1024, 1216):
            starts = tile_starts(length)
            total = np.zeros(length * SCALE)
            for start, weight in zip(starts, tile_weights(starts, length)):
                self.assertTrue(np.isfinite(weight).all())
                total[start * SCALE:(start + SOURCE_TILE) * SCALE] += weight
            np.testing.assert_allclose(total, 1, atol=1e-5)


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


@unittest.skipUnless(torch.cuda.is_available(), "tiles are prepared on the GPU")
class UpscaleTests(unittest.TestCase):
    def test_tiles_join_without_seams_at_twice_the_size(self) -> None:
        ramp = np.linspace(0, 255, 700)[None, :, None] * np.ones((530, 1, 3))
        picture = Image.fromarray(ramp.astype(np.uint8))
        with without_model():
            result = upscale_picture(picture, 2, MagicMock())
        self.assertEqual(result.size, (1400, 1060))
        difference = np.abs(np.asarray(result, dtype=int) - np.asarray(picture.resize(result.size, Image.Resampling.BILINEAR), dtype=int))
        self.assertLessEqual(difference.max(), 2)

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
        from app.models.kandinsky_sr import WeightsFile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.safetensors"
            blocks = {f"blocks.{index}.{name}": torch.full(shape, float(index), dtype=torch.bfloat16)
                      for index in range(4) for name, shape in (("weight", (3, 5)), ("bias", (3,)))}
            save_file(blocks, path)
            module = torch.nn.Linear(5, 3, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
            weights = WeightsFile(path)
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
