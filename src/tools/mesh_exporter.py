"""Pure-CPU 3D surface mesh extraction (marching_cubes) and standard binary STL exporter.

Zero GPU VRAM usage: runs strictly on CPU via scikit-image marching_cubes and outputs
standard binary .stl files plus lightweight JSON geometry for WebGL/Three.js or offline Canvas 3D.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from skimage.measure import marching_cubes

from src.core.contracts import ErrorCode, ToolResult
from src.tools.mpr_viewer import ROI_COLOR_HEX


def write_binary_stl(verts: np.ndarray, faces: np.ndarray, output_stl_path: str | Path, header_text: str = "ClinResearch-Agent STL") -> Path:
    """Write a standard binary STL file (80B header + 4B uint32 count + 50B per triangle)."""
    out_p = Path(output_stl_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    verts_f32 = np.asarray(verts, dtype=np.float32)
    faces_i32 = np.asarray(faces, dtype=np.int32)
    n_faces = int(len(faces_i32))

    # Vectorized triangle vertices: (N, 3, 3)
    tris = verts_f32[faces_i32]
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), 0.0).astype(np.float32)

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.zeros(n_faces, dtype=stl_dtype)
    if n_faces > 0:
        records["normal"] = normals
        records["v0"] = v0
        records["v1"] = v1
        records["v2"] = v2
        records["attr"] = 0

    with out_p.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_faces))
        records.tofile(f)
    return out_p


def extract_surface_from_mask(
    mask_3d: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    step_size: int = 1,
    max_faces: int = 60000,
) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    """Run pure-CPU marching_cubes on a 3D binary mask with 1-voxel zero padding for watertight meshes."""
    binary = (np.asarray(mask_3d) > 0).astype(np.uint8)
    if int(np.count_nonzero(binary)) == 0:
        raise ValueError("empty_mask")

    # Pad by 1 voxel on all 6 sides so boundary-touching masks still produce closed surfaces
    padded = np.pad(binary, pad_width=1, mode="constant", constant_values=0)
    warnings: list[str] = []
    cur_step = max(1, int(step_size))
    verts = np.empty((0, 3), dtype=np.float32)
    faces = np.empty((0, 3), dtype=np.int32)

    for attempt in range(4):
        try:
            v, f, _, _ = marching_cubes(padded, level=0.5, spacing=spacing_mm, step_size=cur_step)
        except (ValueError, RuntimeError):
            if cur_step > 1:
                cur_step = 1
                continue
            raise ValueError("empty_surface")
        # Remove the 1-voxel padding offset in physical mm
        v = np.asarray(v, dtype=np.float32) - np.asarray(spacing_mm, dtype=np.float32)
        f = np.asarray(f, dtype=np.int32)
        verts, faces = v, f
        if len(faces) <= max_faces or attempt == 3:
            break
        cur_step += 1
        warnings.append(f"3D 网格面片数超过上限 {max_faces}，已自动提高 step_size={cur_step} 轻量化降采样。")

    if len(faces) == 0 or len(verts) == 0:
        raise ValueError("empty_surface")
    return verts, faces, cur_step, warnings


def extract_case_surface_meshes(
    *,
    nifti_path: str | Path,
    output_dir: str | Path,
    pseudo_id: str,
    roi_id: str | None = None,
    roi_mask_path: str | Path | None = None,
    lung_mask_path: str | Path | None = None,
    include_lung: bool = True,
    lung_step_size: int = 2,
    roi_step_size: int = 1,
    max_faces: int = 60000,
) -> ToolResult:
    """Extract multi-label 3D surface meshes (lung contour + lesion ROI) and export binary .stl files."""
    img = nib.load(str(nifti_path))
    zooms = img.header.get_zooms()[:3]
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_layers: list[dict[str, Any]] = []
    warnings: list[str] = []
    stl_paths: dict[str, str] = {}

    if include_lung and lung_mask_path and Path(lung_mask_path).exists():
        lung_arr = np.asarray(nib.load(str(lung_mask_path)).get_fdata()) > 0
        if np.any(lung_arr):
            try:
                verts, faces, used_step, w = extract_surface_from_mask(
                    lung_arr, spacing, step_size=lung_step_size, max_faces=max_faces
                )
                warnings.extend(w)
                stl_name = f"{pseudo_id}_lung.stl"
                stl_p = write_binary_stl(verts, faces, out_dir / stl_name, header_text=f"ClinResearch Lung {pseudo_id}")
                stl_paths["lung"] = str(stl_p)
                raw_layers.append(
                    {
                        "layer_id": "lung",
                        "name": "肺部轮廓 (Lung Surface)",
                        "color": "#38bdf8",
                        "default_opacity": 0.22,
                        "step_size": used_step,
                        "stl_filename": stl_name,
                        "verts": verts,
                        "faces": faces,
                    }
                )
            except ValueError:
                warnings.append("肺部掩膜无法提取有效 3D 三角表面，已跳过肺轮廓网格。")

    if roi_mask_path and Path(roi_mask_path).exists():
        roi_arr = np.asarray(nib.load(str(roi_mask_path)).get_fdata()) > 0
        if np.any(roi_arr):
            try:
                verts, faces, used_step, w = extract_surface_from_mask(
                    roi_arr, spacing, step_size=roi_step_size, max_faces=max_faces
                )
                warnings.extend(w)
                tag = roi_id or "ROI"
                stl_name = f"{pseudo_id}_{tag}.stl"
                stl_p = write_binary_stl(verts, faces, out_dir / stl_name, header_text=f"ClinResearch ROI {pseudo_id} {tag}")
                stl_paths["roi"] = str(stl_p)
                raw_layers.append(
                    {
                        "layer_id": "roi",
                        "name": f"病灶 ROI ({tag})",
                        "color": ROI_COLOR_HEX,
                        "default_opacity": 0.85,
                        "step_size": used_step,
                        "stl_filename": stl_name,
                        "verts": verts,
                        "faces": faces,
                    }
                )
            except ValueError:
                warnings.append("病灶 ROI 掩膜无法提取有效 3D 三角表面。")

    if not raw_layers:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_MESH_EMPTY_SURFACE,
            message="输入掩膜为空或无法重建闭合 3D 三角表面，请检查分割 Mask 是否有效。",
            warnings=warnings,
        )

    # Compute shared bounding box center for centered WebGL/Canvas camera orbiting
    all_v = np.vstack([layer["verts"] for layer in raw_layers])
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    center = (vmin + vmax) / 2.0
    extent = float(np.max(vmax - vmin)) if np.any(vmax > vmin) else 1.0

    json_layers: list[dict[str, Any]] = []
    for layer in raw_layers:
        centered_v = np.round(layer["verts"] - center, 3)
        json_layers.append(
            {
                "layer_id": layer["layer_id"],
                "name": layer["name"],
                "color": layer["color"],
                "default_opacity": layer["default_opacity"],
                "step_size": layer["step_size"],
                "stl_filename": layer["stl_filename"],
                "n_vertices": int(len(centered_v)),
                "n_faces": int(len(layer["faces"])),
                "vertices": centered_v.flatten().tolist(),
                "faces": layer["faces"].flatten().tolist(),
            }
        )

    return ToolResult(
        ok=True,
        message=f"纯 CPU 3D 表面重建完成（共 {len(json_layers)} 个图层，已导出标准二进制 .stl）。",
        data={
            "pseudo_id": pseudo_id,
            "roi_id": roi_id,
            "spacing_mm": [round(s, 4) for s in spacing],
            "center_mm": [round(float(c), 3) for c in center],
            "extent_mm": round(extent, 3),
            "layers": json_layers,
            "stl_paths": stl_paths,
        },
        warnings=warnings,
    )
