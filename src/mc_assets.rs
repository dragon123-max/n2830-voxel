use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const TEXTURES: [&str; 17] = [
    "grass_block_top",
    "grass_block_side",
    "dirt",
    "stone",
    "cobblestone",
    "oak_planks",
    "oak_log",
    "oak_log_top",
    "oak_leaves",
    "sand",
    "glass",
    "water_still",
    "coal_ore",
    "iron_ore",
    "gold_ore",
    "diamond_ore",
    "redstone_ore",
];

pub struct TextureSet {
    pub layers: Vec<Vec<u8>>,
    pub names: Vec<String>,
}

fn candidates() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(appdata) = dirs::config_dir() {
        roots.push(appdata.join(".tlauncher/legacy/Minecraft/game/versions"));
    }
    if let Some(appdata) = dirs::config_dir() {
        roots.push(appdata.join(".minecraft/versions"));
    }
    if let Ok(appdata) = std::env::var("APPDATA") {
        roots.push(PathBuf::from(&appdata).join(".tlauncher/legacy/Minecraft/game/versions"));
        roots.push(PathBuf::from(appdata).join(".minecraft/versions"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            roots.push(parent.join("assets"));
        }
    }
    roots.sort();
    roots.dedup();

    let mut jars = Vec::new();
    for root in roots {
        if let Ok(entries) = fs::read_dir(&root) {
            collect_jars(&root, entries, &mut jars);
        }
    }
    jars.sort_by_key(|p| {
        !p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("1.20.1"))
    });
    jars
}

fn collect_jars(root: &Path, entries: fs::ReadDir, out: &mut Vec<PathBuf>) {
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jar"))
        {
            out.push(path);
        } else if path.is_dir() && path != root.join("assets") {
            if let Ok(children) = fs::read_dir(&path) {
                collect_jars(&path, children, out);
            }
        }
    }
}

fn fallback_rgba(name: &str) -> Vec<u8> {
    let colors: [u8; 3] = match name {
        "grass_block_top" => [74, 142, 52],
        "grass_block_side" => [111, 79, 45],
        "dirt" => [119, 82, 48],
        "stone" => [128, 128, 128],
        "cobblestone" => [105, 105, 105],
        "oak_planks" => [178, 139, 91],
        "oak_log" => [111, 77, 42],
        "oak_log_top" => [181, 145, 91],
        "oak_leaves" => [62, 124, 48],
        "sand" => [214, 198, 144],
        "glass" => [210, 230, 236],
        "water_still" => [48, 92, 180],
        "coal_ore" => [70, 70, 70],
        "iron_ore" => [185, 145, 120],
        "gold_ore" => [205, 170, 55],
        "diamond_ore" => [90, 220, 220],
        "redstone_ore" => [170, 35, 35],
        _ => [255, 0, 255],
    };
    let mut pixels = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16 {
        for x in 0..16 {
            let variation = (((x * 13 + y * 7) % 17) as i16 - 8).clamp(-6, 6) as i8;
            pixels.extend_from_slice(&[
                (colors[0] as i16 + variation as i16).clamp(0, 255) as u8,
                (colors[1] as i16 + variation as i16).clamp(0, 255) as u8,
                (colors[2] as i16 + variation as i16).clamp(0, 255) as u8,
                if name == "glass" { 160 } else { 255 },
            ]);
        }
    }
    pixels
}

fn resize_rgba(bytes: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let rgba = image::load_from_memory(bytes)
        .map_err(|e| e.to_string())?
        .to_rgba8();
    let (width, height) = rgba.dimensions();
    let mut resized = if width >= 16
        && height >= 16
        && (width > 16 || height > 16)
    {
        image::imageops::crop_imm(&rgba, 0, 0, 16, 16).to_image()
    } else if width == 16 && height == 16 {
        rgba
    } else {
        image::imageops::resize(&rgba, 16, 16, image::imageops::FilterType::Nearest)
    };
    if name == "grass_block_top" || name == "oak_leaves" {
        for pixel in resized.pixels_mut() {
            let lum =
                ((pixel[0] as u16 + pixel[1] as u16 + pixel[2] as u16) / 3).clamp(0, 255) as u8;
            let (r, g, b) = if name == "grass_block_top" {
                (lum / 2, lum.max(120), lum / 3)
            } else {
                (lum / 3, lum.max(110), lum / 3)
            };
            *pixel = image::Rgba([r, g, b, pixel[3]]);
        }
    }
    let pixels = resized.into_raw();
    if pixels.len() != 16 * 16 * 4 {
        return Err(format!(
            "normalized texture buffer has {} bytes instead of {}",
            pixels.len(),
            16 * 16 * 4
        ));
    }
    Ok(pixels)
}

pub fn load(mut log: impl FnMut(&str)) -> Result<TextureSet, String> {
    let jars = candidates();
    log(&format!("Minecraft .jar candidates: {}", jars.len()));
    for jar in jars {
        log(&format!("Trying Minecraft .jar: {}", jar.display()));
        let file = match File::open(&jar) {
            Ok(file) => file,
            Err(error) => {
                log(&format!("Cannot open .jar {}: {error}", jar.display()));
                continue;
            }
        };
        if let Ok(mut archive) = zip::ZipArchive::new(file) {
            let mut layers = Vec::new();
            let mut names = Vec::new();
            for name in TEXTURES {
                let path = format!("assets/minecraft/textures/block/{name}.png");
                let mut bytes = Vec::new();
                if let Ok(mut entry) = archive.by_name(&path) {
                    if let Err(error) = entry.read_to_end(&mut bytes) {
                        log(&format!("Cannot read {path}: {error}"));
                    }
                }
                let rgba = if !bytes.is_empty() {
                    resize_rgba(&bytes, name).unwrap_or_else(|error| {
                        log(&format!("Cannot resize {name}: {error}; using fallback"));
                        fallback_rgba(name)
                    })
                } else {
                    fallback_rgba(name)
                };
                layers.push(rgba);
                names.push(name.to_string());
            }
            log(&format!("Loaded textures from {}", jar.display()));
            return Ok(TextureSet { layers, names });
        } else {
            log(&format!("Not a readable zip/jar: {}", jar.display()));
        }
    }
    log("No readable Minecraft .jar found; using built-in fallback textures");
    let layers = TEXTURES.iter().map(|name| fallback_rgba(name)).collect();
    Ok(TextureSet {
        layers,
        names: TEXTURES.iter().map(|n| n.to_string()).collect(),
    })
}
