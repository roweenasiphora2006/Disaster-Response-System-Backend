import numpy as np
import pytest
import rasterio
from affine import Affine

from src.constants import S1_BANDS, S2_BANDS
from src.inference.from_file import SingleRasterDataset, validate_inference_inputs


def _write_raster(path, bands, *, invalid_pixel=False, descriptions=None):
    y, x = np.indices((128, 128), dtype=np.float32)
    values = np.stack([index * 100 + x + y for index in range(len(bands))]).astype(np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=128,
        height=128,
        count=len(bands),
        dtype="float32",
        crs="EPSG:32646",
        transform=Affine(4, 0, 262140, 0, -4, 2897870),
        nodata=np.nan,
    ) as output:
        output.write(values)
        for index, name in enumerate(descriptions or bands, start=1):
            output.set_band_description(index, name)
        if invalid_pixel:
            mask = np.full((128, 128), 255, dtype=np.uint8)
            mask[12, 19] = 0
            output.write_mask(mask)


def _write_four_inputs(tmp_path, *, invalid_role=None, reordered_role=None):
    paths = {}
    for role, bands in (
        ("s1_pre", S1_BANDS),
        ("s1_post", S1_BANDS),
        ("s2_pre", S2_BANDS),
        ("s2_post", S2_BANDS),
    ):
        path = tmp_path / f"{role}.tif"
        descriptions = list(bands)
        if role == reordered_role:
            descriptions[0], descriptions[1] = descriptions[1], descriptions[0]
        _write_raster(
            path,
            bands,
            invalid_pixel=role == invalid_role,
            descriptions=descriptions,
        )
        paths[role] = path
    return paths


def test_valid_prepared_inputs_pass_preflight_and_torchgeo_loader(tmp_path):
    paths = _write_four_inputs(tmp_path)
    metadata = validate_inference_inputs(paths)

    assert set(metadata) == {"s1_pre", "s1_post", "s2_pre", "s2_post"}
    assert metadata["s2_post"]["resolution_meters"] == [4.0, 4.0]
    dataset = SingleRasterDataset(str(paths["s2_post"]), all_bands=S2_BANDS)
    sample = dataset[dataset.bounds]
    assert tuple(sample["image"].shape) == (12, 128, 128)
    assert np.isfinite(sample["image"].numpy()).all()


def test_preflight_rejects_masked_pixels_without_filling_them(tmp_path):
    paths = _write_four_inputs(tmp_path, invalid_role="s2_post")

    with pytest.raises(ValueError, match="1 masked/nodata pixels"):
        validate_inference_inputs(paths)


def test_preflight_rejects_band_order_mismatch(tmp_path):
    paths = _write_four_inputs(tmp_path, reordered_role="s2_pre")

    with pytest.raises(ValueError, match="exact order"):
        validate_inference_inputs(paths)
