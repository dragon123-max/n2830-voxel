use std::collections::HashMap;

pub const CX: usize = 16;
pub const CY: usize = 128;
pub const CZ: usize = 16;
pub const BLOCK_COUNT: usize = CX * CY * CZ;

#[derive(Clone)]
pub struct Chunk {
    pub blocks: [u16; BLOCK_COUNT],
    palette: Vec<u16>,
}

impl Chunk {
    pub fn index(x: usize, y: usize, z: usize) -> usize {
        x + CX * (z + CZ * y)
    }

    pub fn at(&self, x: i32, y: i32, z: i32) -> u16 {
        if x < 0 || z < 0 || y < 0 || x >= CX as i32 || y >= CY as i32 || z >= CZ as i32 {
            return 0;
        }
        self.blocks[Self::index(x as usize, y as usize, z as usize)]
    }

    pub fn set(&mut self, x: i32, y: i32, z: i32, block: u16) {
        if x >= 0
            && z >= 0
            && y >= 0
            && x < CX as i32
            && y < CY as i32
            && z < CZ as i32
        {
            self.blocks[Self::index(x as usize, y as usize, z as usize)] = block;
        }
    }

    pub fn generate(cx: i32, cz: i32) -> Self {
        let mut blocks = [0u16; BLOCK_COUNT];
        for z in 0..CZ {
            for x in 0..CX {
                let wx = cx * CX as i32 + x as i32;
                let wz = cz * CZ as i32 + z as i32;
                let hills = ((wx as f32 * 0.16).sin() * 3.0
                    + (wz as f32 * 0.11).cos() * 2.5
                    + ((wx + wz) as f32 * 0.07).sin())
                .round() as i32;
                let ground = (34 + hills).clamp(18, 54) as usize;
                for y in 0..CY {
                    let block = if y == 0 {
                        3
                    } else if y < ground - 4 {
                            let ore_roll = ((wx * 73856093 ^ wz * 19349663 ^ y as i32 * 83492791)
                                & 0x7fffffff)
                                % 100;
                            if y > 5 && y < 12 && ore_roll < 3 {
                                15
                            } else if y > 8 && y < ground - 8 && ore_roll < 5 {
                                16
                            } else if y > 12 && y < ground - 7 && ore_roll < 7 {
                                14
                            } else if y > 18 && y < ground - 6 && ore_roll < 9 {
                                13
                            } else if y > 22 && y < ground - 5 && ore_roll < 13 {
                                12
                            } else {
                                4
                            }
                    } else if y < ground {
                        2
                    } else if y == ground {
                        if ground < 35 {
                            10
                        } else {
                            1
                        }
                    } else if y > ground && y < 58 {
                        11
                    } else {
                        0
                    };
                    blocks[Self::index(x, y, z)] = block;
                }
            }
        }
        // A few deterministic oak trunks and leaves, kept deliberately small for the lightweight step.
        for (lx, lz) in [(4, 4), (11, 12)] {
            let wx = cx * CX as i32 + lx as i32;
            let wz = cz * CZ as i32 + lz as i32;
            let ground = (34
                + (((wx as f32 * 0.16).sin() * 3.0
                    + (wz as f32 * 0.11).cos() * 2.5
                    + ((wx + wz) as f32 * 0.07).sin())
                .round()) as i32)
                .clamp(18, 54);
            for y in ground + 1..ground + 5 {
                if y < CY as i32 {
                    blocks[Self::index(lx, y as usize, lz)] = 7;
                }
            }
            for dy in ground + 3..ground + 7 {
                for dz in -2..=2 {
                    for dx in -2..=2 {
                        if dx * dx + dz * dz + (dy - ground - 5).abs() <= 5 {
                            let x = lx as i32 + dx;
                            let z = lz as i32 + dz;
                            let y = dy;
                            if x >= 0
                                && z >= 0
                                && x < CX as i32
                                && z < CZ as i32
                                && y < CY as i32
                                && blocks[Self::index(x as usize, y as usize, z as usize)] == 0
                            {
                                blocks[Self::index(x as usize, y as usize, z as usize)] = 9;
                            }
                        }
                    }
                }
            }
        }
        let palette: Vec<u16> = blocks
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        Self { blocks, palette }
    }

    pub fn palette_len(&self) -> usize {
        self.palette.len()
    }
}

pub struct ChunkPool {
    free: Vec<Chunk>,
    in_use: HashMap<(i32, i32), Chunk>,
}

impl ChunkPool {
    pub fn new() -> Self {
        Self {
            free: Vec::new(),
            in_use: HashMap::new(),
        }
    }
    pub fn get(&mut self, cx: i32, cz: i32) -> &Chunk {
        self.in_use
            .entry((cx, cz))
            .or_insert_with(|| self.free.pop().unwrap_or_else(|| Chunk::generate(cx, cz)))
    }

    pub fn get_mut(&mut self, cx: i32, cz: i32) -> &mut Chunk {
        self.in_use
            .entry((cx, cz))
            .or_insert_with(|| self.free.pop().unwrap_or_else(|| Chunk::generate(cx, cz)))
    }
}

pub struct ChunkMesh {
    pub vertices: Vec<u32>,
    pub indices: Vec<u32>,
}

impl ChunkMesh {
    fn add_quad(
        vertices: &mut Vec<u32>,
        indices: &mut Vec<u32>,
        origin: (usize, usize, usize),
        face: u32,
        w: u32,
        h: u32,
        tex: u32,
        ao: u32,
    ) {
        let base = (vertices.len() / 2) as u32;
        let d0 = (origin.0 as u32) | ((origin.1 as u32) << 5) | ((origin.2 as u32) << 12);
        let d1 = face | (w << 3) | (h << 8) | (tex << 16) | (ao << 24);
        for _ in 0..4 {
            vertices.push(d0);
            vertices.push(d1);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    pub fn from_chunk(chunk: &Chunk) -> Self {
        Self::from_chunk_at(chunk, 0, 0)
    }

    pub fn from_chunk_at(chunk: &Chunk, chunk_x: i32, chunk_z: i32) -> Self {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let tex_for = |b: u16, face: usize| match b {
            1 => match face {
                2 => 0,
                3 => 2,
                _ => 1,
            },
            2 => 2,
            3 => 1,
            4 => 3,
            7 => if face == 2 { 7 } else { 6 },
            9 => 8,
            10 => 9,
            11 => 11,
            12 => 12,
            13 => 13,
            14 => 14,
            15 => 15,
            16 => 16,
            _ => 4,
        };

        // X planes: binary occupancy rows are represented by u64 masks per key.
        for x in 0..CX {
            for face in [0usize, 1] {
                let mut keys = [0u16; CZ * CY];
                for y in 0..CY {
                    for z in 0..CZ {
                        let b = chunk.at(x as i32, y as i32, z as i32);
                        if b == 0 {
                            continue;
                        }
                        let nx = x as i32 + (if face == 0 { 1 } else { -1 });
                        if chunk.at(nx, y as i32, z as i32) == 0 {
                            keys[z + CZ * y] = b;
                        }
                    }
                }
                greedy_2d(&keys, 16, 128, &mut |ox, oy, w, h, key| {
                    let origin = (
                        x as i32 + chunk_x * CX as i32,
                        oy as i32,
                        ox as i32 + chunk_z * CZ as i32,
                    );
                    add_packed_quad(
                        &mut vertices,
                        &mut indices,
                        origin,
                        face as u32,
                        w as u32,
                        h as u32,
                        tex_for(key, face),
                        0,
                    );
                });
            }
        }
        // Y planes.
        for y in 0..CY {
            for face in [2usize, 3] {
                let mut keys = [0u16; CX * CZ];
                for z in 0..CZ {
                    for x in 0..CX {
                        let b = chunk.at(x as i32, y as i32, z as i32);
                        if b == 0 {
                            continue;
                        }
                        let ny = y as i32 + (if face == 2 { 1 } else { -1 });
                        if chunk.at(x as i32, ny, z as i32) == 0 {
                            keys[x + CX * z] = b;
                        }
                    }
                }
                greedy_2d(&keys, 16, 16, &mut |ox, oz, w, h, key| {
                    add_packed_quad(
                        &mut vertices,
                        &mut indices,
                        (ox as i32 + chunk_x * CX as i32, y as i32, oz as i32 + chunk_z * CZ as i32),
                        face as u32,
                        w as u32,
                        h as u32,
                        tex_for(key, face),
                        0,
                    );
                });
            }
        }
        // Z planes.
        for z in 0..CZ {
            for face in [4usize, 5] {
                let mut keys = [0u16; CX * CY];
                for y in 0..CY {
                    for x in 0..CX {
                        let b = chunk.at(x as i32, y as i32, z as i32);
                        if b == 0 {
                            continue;
                        }
                        let nz = z as i32 + (if face == 4 { 1 } else { -1 });
                        if chunk.at(x as i32, y as i32, nz) == 0 {
                            keys[x + CX * y] = b;
                        }
                    }
                }
                greedy_2d(&keys, 16, 128, &mut |ox, oy, w, h, key| {
                    add_packed_quad(
                        &mut vertices,
                        &mut indices,
                        (ox as i32 + chunk_x * CX as i32, oy as i32, z as i32 + chunk_z * CZ as i32),
                        face as u32,
                        w as u32,
                        h as u32,
                        tex_for(key, face),
                        0,
                    );
                });
            }
        }
        Self { vertices, indices }
    }
}

fn add_packed_quad(
    vertices: &mut Vec<u32>,
    indices: &mut Vec<u32>,
    origin: (i32, i32, i32),
    face: u32,
    w: u32,
    h: u32,
    tex: u32,
    ao: u32,
) {
    let base = (vertices.len() / 2) as u32;
    // Seven bits per horizontal axis; a fixed +32 offset keeps negative chunks unsigned.
    let d0 = (((origin.0 + 32) as u32) & 127)
        | ((origin.1 as u32 & 127) << 7)
        | (((origin.2 + 32) as u32 & 127) << 14);
    let d1 = face | (w << 3) | (h << 8) | (tex << 16) | (ao << 24);
    for _ in 0..4 {
        vertices.push(d0);
        vertices.push(d1);
    }
    if matches!(face, 0 | 2 | 5) {
        indices.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
    } else {
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn greedy_2d<F: FnMut(usize, usize, usize, usize, u16)>(
    keys: &[u16],
    width: usize,
    height: usize,
    emit: &mut F,
) {
    let mut used = [0u64; 128];
    for row in 0..height {
        for col in 0..width {
            let i = row * width + col;
            if i >= keys.len() || keys[i] == 0 || (used[row] & (1u64 << col)) != 0 {
                continue;
            }
            let key = keys[i];
            let mut w = 1usize;
            while col + w < width
                && row * width + col + w < keys.len()
                && keys[row * width + col + w] == key
                && (used[row] & (1u64 << (col + w))) == 0
            {
                w += 1;
            }
            let mut h = 1usize;
            loop {
                if row + h >= height {
                    break;
                }
                let mut all = true;
                for dx in 0..w {
                    let j = (row + h) * width + col + dx;
                    if j >= keys.len()
                        || keys[j] != key
                        || (used[row + h] & (1u64 << (col + dx))) != 0
                    {
                        all = false;
                        break;
                    }
                }
                if !all {
                    break;
                }
                h += 1;
            }
            for dy in 0..h {
                for dx in 0..w {
                    used[row + dy] |= 1u64 << (col + dx);
                }
            }
            emit(col, row, w, h, key);
        }
    }
}
