# n2830-voxel

A lightweight, high-FPS Minecraft-style voxel engine written in **Rust + OpenGL 4.0 Core (`glow`)**, specifically engineered to run smoothly on ultra-low-end hardware (**Intel Celeron N2830, 2-core CPU, single-channel DDR3L RAM, Intel HD Graphics Bay Trail OpenGL 4.0.0**).

## Key Architecture & Optimizations
- **OpenGL 4.0 Core (`glow` + `glutin` + `winit`):** Direct driver communication with VSync disabled (`150–460+ FPS` on Intel HD Bay Trail).
- **Binary Greedy Meshing (`u64` bitwise):** Fast face culling and merging on a background worker thread.
- **Vertex Packing (`uvec2`):** Compact vertex attributes unpacked via raw integer attributes (`glVertexAttribIPointer`) in GLSL `#version 400 core`.
- **Chunk Pooling & Mega VBO/EBO:** Pre-allocated GPU buffers rendered via `glDrawElementsBaseVertex` to eliminate allocation stutter.
- **Direct Vanilla `.jar` Texture Loader:** Extracts 16x16 block textures directly from local Minecraft `.jar` files into a `GL_TEXTURE_2D_ARRAY` (with built-in procedural fallback textures).

## Current Status & Looking for Contributors!
- [x] OpenGL 4.0 Core window, camera controller, FPS counter
- [x] `5x5` dynamic chunk streaming, underground ores, block breaking & placing
- [ ] **Help Needed:** Fixing `GL_TEXTURE_2D_ARRAY` black rendering quirk on Intel Bay Trail Windows drivers (`Build 10.18.10.5161`)
- [ ] **Future Roadmap:** Blockbench `.json` entity/mob model loader, `.ogg` sound playback, survival mechanics & crafting.

Contributions, issues, and PRs are warmly welcome!
