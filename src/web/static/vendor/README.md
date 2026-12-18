# Offline Vendor Assets (`LOCAL_ONLY`)

Place an offline `three.min.js` (Three.js UMD/global build) in this directory to enable
hardware-accelerated WebGL Three.js rendering in the **3D 表面模型** tab without any
external CDN requests.

When `three.min.js` is not present (or when browser WebGL is disabled in a hospital
intranet workstation), ClinResearch Agent automatically falls back to its built-in
zero-dependency Canvas 3D software renderer (360° mouse drag rotation, zoom, per-layer
opacity/visibility controls) plus standard binary `.stl` download.
