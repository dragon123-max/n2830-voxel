mod chunk;
mod gl_backend;
mod mc_assets;

use crate::chunk::{ChunkMesh, ChunkPool};
use gl_backend::{MegaDraw, PackedMegaBuffer, ShaderProgram, Texture2DArray, UniformBuffer};
use glam::{Mat4, Vec3};
use glow::HasContext;
use glow::{NativeBuffer, NativeVertexArray};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{
    ContextApi, ContextAttributesBuilder, GlProfile, NotCurrentGlContext, Version,
};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use glutin_winit::{DisplayBuilder, GlWindow};
use raw_window_handle::HasWindowHandle;
use std::ffi::CString;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

static LOG_FILE: OnceLock<Mutex<std::fs::File>> = OnceLock::new();

fn log_path() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.join("voxel-log.txt")))
        .unwrap_or_else(|| std::path::PathBuf::from("voxel-log.txt"))
}

fn init_logging() -> Result<(), String> {
    let path = log_path();
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    LOG_FILE.set(Mutex::new(file)).map_err(|_| "log already initialized".to_string())?;
    startup_log(&format!("Startup log: {}", path.display()));
    Ok(())
}

fn startup_log(message: &str) {
    eprintln!("{message}");
    if let Some(log) = LOG_FILE.get() {
        if let Ok(mut log) = log.lock() {
            let _ = writeln!(log, "{message}");
            let _ = log.flush();
        }
    }
}

fn report_fatal(message: &str) {
    startup_log(&format!("FATAL: {message}"));
    #[cfg(target_os = "windows")]
    {
        use std::ffi::OsStr;
        use std::ffi::c_void;
        use std::iter::once;
        use std::os::windows::ffi::OsStrExt;

        #[link(name = "user32")]
        extern "system" {
            fn MessageBoxW(
                hwnd: *mut c_void,
                text: *const u16,
                caption: *const u16,
                kind: u32,
            ) -> i32;
        }

        fn wide(value: &str) -> Vec<u16> {
            OsStr::new(value).encode_wide().chain(once(0)).collect()
        }
        let title = wide("N2830 Voxel - startup error");
        let text = wide(message);
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                text.as_ptr(),
                title.as_ptr(),
                0x00000010,
            );
        }
    }
}

fn gl_error(gl: &Arc<glow::Context>, step: &str) -> Result<(), String> {
    unsafe {
        let error = gl.get_error();
        if error == glow::NO_ERROR {
            startup_log(&format!("GL OK: {step}"));
            Ok(())
        } else {
            Err(format!("{step}: OpenGL error 0x{error:x}"))
        }
    }
}

struct Engine {
    window: Option<Window>,
    gl: Option<Arc<glow::Context>>,
    surface: Option<glutin::surface::Surface<WindowSurface>>,
    context: Option<glutin::context::PossiblyCurrentContext>,
    shader: Option<ShaderProgram>,
    packed: Option<PackedMegaBuffer>,
    texture: Option<Texture2DArray>,
    mesh_rx: Option<mpsc::Receiver<Vec<(i32, i32, ChunkMesh)>>>,
    chunk_pool: ChunkPool,
    mesh_draws: Vec<MegaDraw>,
    crosshair: Option<(NativeVertexArray, NativeBuffer)>,
    crosshair_shader: Option<ShaderProgram>,
    camera_ubo: Option<UniformBuffer>,
    camera_pos: Vec3,
    yaw: f32,
    pitch: f32,
    keys: [bool; 4],
    space: bool,
    shift: bool,
    mouse_captured: bool,
    last_frame: Instant,
    fps_start: Instant,
    fps_frames: u32,
    first_frame_rendered: bool,
    selected_block: u16,
}

impl Engine {
    fn new() -> Self {
        Self {
            window: None,
            gl: None,
            surface: None,
            context: None,
            shader: None,
            packed: None,
            texture: None,
            mesh_rx: None,
            chunk_pool: ChunkPool::new(),
            mesh_draws: Vec::new(),
            crosshair: None,
            crosshair_shader: None,
            camera_ubo: None,
            camera_pos: Vec3::new(0.0, 58.0, -38.0),
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -0.32,
            keys: [false; 4],
            space: false,
            shift: false,
            mouse_captured: false,
            last_frame: Instant::now(),
            fps_start: Instant::now(),
            fps_frames: 0,
            first_frame_rendered: false,
            selected_block: 1,
        }
    }

    fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
    }

    fn rebuild_world_mesh(&mut self) {
        let Some(gl) = &self.gl else {
            return;
        };
        let mut meshes = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                let chunk = self.chunk_pool.get(cx, cz);
                meshes.push((cx, cz, ChunkMesh::from_chunk_at(chunk, cx, cz)));
            }
        }
        let (vertices, indices, draws) = combine_world_meshes(&meshes);
        if let Ok(packed) = PackedMegaBuffer::new(gl, &vertices, &indices) {
            self.packed = Some(packed);
            self.mesh_draws = draws;
        }
    }

    fn block_at_world(&mut self, x: i32, y: i32, z: i32) -> u16 {
        if y < 0 || y >= crate::chunk::CY as i32 {
            return 0;
        }
        let cx = x.div_euclid(crate::chunk::CX as i32);
        let cz = z.div_euclid(crate::chunk::CZ as i32);
        if !(-2..=2).contains(&cx) || !(-2..=2).contains(&cz) {
            return 0;
        }
        let lx = x.rem_euclid(crate::chunk::CX as i32);
        let lz = z.rem_euclid(crate::chunk::CZ as i32);
        self.chunk_pool.get(cx, cz).at(lx, y, lz)
    }

    fn set_block_world(&mut self, x: i32, y: i32, z: i32, block: u16) -> bool {
        if y < 0 || y >= crate::chunk::CY as i32 {
            return false;
        }
        let cx = x.div_euclid(crate::chunk::CX as i32);
        let cz = z.div_euclid(crate::chunk::CZ as i32);
        if !(-2..=2).contains(&cx) || !(-2..=2).contains(&cz) {
            return false;
        }
        let lx = x.rem_euclid(crate::chunk::CX as i32);
        let lz = z.rem_euclid(crate::chunk::CZ as i32);
        self.chunk_pool.get_mut(cx, cz).set(lx, y, lz, block);
        true
    }

    fn raycast(&mut self) -> Option<(i32, i32, i32, i32, i32, i32)> {
        let forward = self.forward();
        let mut previous = (
            self.camera_pos.x.floor() as i32,
            self.camera_pos.y.floor() as i32,
            self.camera_pos.z.floor() as i32,
        );
        for i in 1..=160 {
            let p = self.camera_pos + forward * (i as f32 * 0.05);
            let block = (p.x.floor() as i32, p.y.floor() as i32, p.z.floor() as i32);
            if self.block_at_world(block.0, block.1, block.2) != 0 {
                return Some((previous.0, previous.1, previous.2, block.0, block.1, block.2));
            }
            previous = block;
        }
        None
    }

    fn update_camera(&mut self, dt: f32) {
        let forward = self.forward();
        let right = Vec3::new(-forward.z, 0.0, forward.x).normalize_or_zero();
        let mut motion = Vec3::ZERO;
        if self.keys[0] {
            motion += forward;
        }
        if self.keys[1] {
            motion -= right;
        }
        if self.keys[2] {
            motion -= forward;
        }
        if self.keys[3] {
            motion += right;
        }
        if self.space {
            motion.y += 1.0;
        }
        if self.shift {
            motion.y -= 1.0;
        }
        if motion != Vec3::ZERO {
            self.camera_pos += motion.normalize() * 3.0 * dt;
        }
    }

    fn render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.update_camera(dt);
        let Some(window) = &self.window else {
            return;
        };
        let Some(gl) = &self.gl else {
            return;
        };
        let Some(surface) = &self.surface else {
            return;
        };
        let Some(context) = &self.context else {
            return;
        };

        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        unsafe {
            gl.viewport(0, 0, size.width as i32, size.height as i32);
            gl.clear_color(0.53, 0.81, 0.98, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        }
        let forward = self.forward();
        let view = Mat4::look_to_rh(self.camera_pos, forward, Vec3::Y);
        let aspect = size.width as f32 / size.height as f32;
        let projection = Mat4::perspective_rh_gl(60.0_f32.to_radians(), aspect, 0.1, 100.0);
        if self.packed.is_none() {
            if let Some(meshes) = self.mesh_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
                let (vertices, indices, draws) = combine_world_meshes(&meshes);
                match PackedMegaBuffer::new(gl, &vertices, &indices) {
                    Ok(packed) => {
                        startup_log(&format!(
                            "5. MegaBuffer allocated: {} chunks, {} vertex bytes, {} index bytes",
                            draws.len(),
                            vertices.len() * std::mem::size_of::<[u32; 2]>(),
                            indices.len() * std::mem::size_of::<u32>()
                        ));
                        self.packed = Some(packed);
                        self.mesh_draws = draws;
                    }
                    Err(error) => report_fatal(&format!("MegaBuffer allocation failed: {error}")),
                }
            }
        }
        if let Some(shader) = &self.shader {
            shader.use_program();
            let mvp = projection * view;
            if let Some(ubo) = &self.camera_ubo {
                let mut bytes = [0u8; 64];
                for (i, value) in mvp.to_cols_array().iter().enumerate() {
                    bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_ne_bytes());
                }
                ubo.update(&bytes);
            }
            if let Some(texture) = &self.texture {
                texture.bind(0);
            }
            let drew_frame = if let Some(packed) = &self.packed {
                packed.draw(&self.mesh_draws);
                true
            } else {
                false
            };
            unsafe {
                gl.disable(glow::DEPTH_TEST);
                gl.disable(glow::CULL_FACE);
                if let (Some(shader), Some((vao, _))) = (&self.crosshair_shader, &self.crosshair) {
                    shader.use_program();
                    gl.bind_vertex_array(Some(*vao));
                    gl.draw_arrays(glow::LINES, 0, 4);
                    gl.bind_vertex_array(None);
                }
                gl.enable(glow::DEPTH_TEST);
                gl.enable(glow::CULL_FACE);
            }
            if drew_frame
                && surface.swap_buffers(context).is_ok()
                && !self.first_frame_rendered
            {
                startup_log("7. First frame rendered and swapped successfully!");
                self.first_frame_rendered = true;
            } else if !drew_frame {
                let _ = surface.swap_buffers(context);
            }
        }

        self.fps_frames += 1;
        let elapsed = self.fps_start.elapsed();
        if elapsed.as_secs_f32() >= 0.5 {
            let fps = self.fps_frames as f32 / elapsed.as_secs_f32();
            let version = unsafe { gl.get_parameter_string(glow::VERSION) };
            let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
            let triangles = self
                .packed
                .as_ref()
                .map(|p| p.index_count() / 3)
                .unwrap_or(0);
            window.set_title(&format!("N2830 Voxel | {} | {renderer} | GL {version} | FPS: {fps:.1} | chunks: {} | triangles: {triangles}", block_name(self.selected_block), self.mesh_draws.len()));
            self.fps_frames = 0;
            self.fps_start = Instant::now();
        }
    }
}

impl ApplicationHandler for Engine {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        startup_log("1. Creating winit window");
        let template = ConfigTemplateBuilder::new()
            .with_alpha_size(8)
            .with_depth_size(24);
        let attributes = Window::default_attributes()
            .with_title("N2830 Voxel")
            .with_inner_size(LogicalSize::new(960, 540));
        let display_builder = DisplayBuilder::new().with_window_attributes(Some(attributes));
        let (window, gl_config) = match display_builder.build(event_loop, template, |mut configs| {
            configs.next().expect("no usable OpenGL pixel configuration")
        }) {
            Ok(result) => result,
            Err(error) => {
                report_fatal(&format!("failed to create winit/OpenGL display: {error:?}"));
                event_loop.exit();
                return;
            }
        };
        let window = match window {
            Some(window) => window,
            None => {
                report_fatal("winit did not create a window");
                event_loop.exit();
                return;
            }
        };

        let raw_window = window.window_handle().ok().map(|h| h.as_raw());
        startup_log("2. Initializing glutin OpenGL 4.0 Core (fallback 3.3 Core)");
        let mut context_result = None;
        for version in [Version::new(4, 0), Version::new(3, 3)] {
            let context_attributes = ContextAttributesBuilder::new()
                .with_profile(GlProfile::Core)
                .with_context_api(ContextApi::OpenGl(Some(version)))
                .build(raw_window);
            match unsafe { gl_config.display().create_context(&gl_config, &context_attributes) } {
                Ok(context) => {
                    context_result = Some((context, version));
                    break;
                }
                Err(error) => startup_log(&format!("OpenGL {version:?} context unavailable: {error}")),
            }
        }
        let (not_current, context_version) = match context_result {
            Some(result) => result,
            None => {
                report_fatal("failed to create OpenGL 4.0 or 3.3 Core context");
                event_loop.exit();
                return;
            }
        };
        let surface_attributes = match window
            .build_surface_attributes(SurfaceAttributesBuilder::<WindowSurface>::new())
        {
            Ok(attributes) => attributes,
            Err(error) => {
                report_fatal(&format!("failed to build surface attributes: {error}"));
                event_loop.exit();
                return;
            }
        };
        let surface = match unsafe {
            gl_config
                .display()
                .create_window_surface(&gl_config, &surface_attributes)
        } {
            Ok(surface) => surface,
            Err(error) => {
                report_fatal(&format!("failed to create window surface: {error}"));
                event_loop.exit();
                return;
            }
        };
        let context = match not_current.make_current(&surface) {
            Ok(context) => context,
            Err(error) => {
                report_fatal(&format!("failed to make OpenGL context current: {error}"));
                event_loop.exit();
                return;
            }
        };
        let _ = surface.set_swap_interval(&context, SwapInterval::DontWait);

        let display = gl_config.display();
        let gl = Arc::new(unsafe {
            glow::Context::from_loader_function(|symbol| {
                let symbol = CString::new(symbol).unwrap_or_default();
                display.get_proc_address(&symbol)
            })
        });
        startup_log(&format!(
            "OpenGL context active: requested {:?}; version {}; renderer {}",
            context_version,
            unsafe { gl.get_parameter_string(glow::VERSION) },
            unsafe { gl.get_parameter_string(glow::RENDERER) }
        ));
        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
        }

        startup_log("3. Compiling shaders");
        let (vertex_source, fragment_source) = if unsafe { gl.get_parameter_string(glow::VERSION) }
            .starts_with("3.")
        {
            (
                VERTEX_SHADER.replace("#version 400 core", "#version 330 core"),
                FRAGMENT_SHADER.replace("#version 400 core", "#version 330 core"),
            )
        } else {
            (VERTEX_SHADER.to_string(), FRAGMENT_SHADER.to_string())
        };
        let shader = match ShaderProgram::from_sources(&gl, &vertex_source, &fragment_source) {
            Ok(shader) => shader,
            Err(error) => {
                report_fatal(&format!("shader initialization failed: {error}"));
                event_loop.exit();
                return;
            }
        };
        let crosshair_vertex_source = CROSSHAIR_SHADER.replace("#version 400 core", "#version 330 core");
        let crosshair_fragment_source = CROSSHAIR_FRAGMENT.replace("#version 400 core", "#version 330 core");
        let is_gl3 = unsafe { gl.get_parameter_string(glow::VERSION) }.starts_with("3.");
        let crosshair_shader = ShaderProgram::from_sources(
            &gl,
            if is_gl3 { &crosshair_vertex_source } else { CROSSHAIR_SHADER },
            if is_gl3 { &crosshair_fragment_source } else { CROSSHAIR_FRAGMENT },
        ).ok();
        let crosshair = if crosshair_shader.is_some() {
            unsafe {
                let vao = gl.create_vertex_array().ok();
                let vbo = gl.create_buffer().ok();
                if let (Some(vao), Some(vbo)) = (vao, vbo) {
                    gl.bind_vertex_array(Some(vao));
                    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                    let points: [f32; 8] = [-0.025, 0.0, 0.025, 0.0, 0.0, -0.025, 0.0, 0.025];
                    let bytes = std::slice::from_raw_parts(points.as_ptr().cast::<u8>(), points.len()*4);
                    gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STATIC_DRAW);
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
                    gl.bind_vertex_array(None);
                    Some((vao,vbo))
                } else { None }
            }
        } else { None };
        if let Err(error) = gl_error(&gl, "shader compilation/link") {
            report_fatal(&error);
            event_loop.exit();
            return;
        }
        shader.uniform_block_binding("Camera", 0);
        shader.uniform_texture("u_textures", 0);
        let camera_ubo = UniformBuffer::new(&gl, 0, 64).ok();
        startup_log("4. Loading texture .jar assets");
        let texture_set = match mc_assets::load(|message| startup_log(message)) {
            Ok(set) => set,
            Err(error) => {
                report_fatal(&format!("texture loading failed: {error}"));
                event_loop.exit();
                return;
            }
        };
        let texture = Texture2DArray::new(&gl, 16, 16, texture_set.layers.len() as i32).ok();
        if let Some(texture) = &texture {
            let layers: Vec<&[u8]> = texture_set
                .layers
                .iter()
                .map(|layer| layer.as_slice())
                .collect();
            texture
                .upload_rgba8(
                    16,
                    16,
                    layers.len() as i32,
                    &layers,
                    &texture_set.names,
                )
                .ok();
        }
        if let Err(error) = gl_error(&gl, "texture upload") {
            report_fatal(&error);
            event_loop.exit();
            return;
        }
        startup_log("5. Building 5x5 chunk world");
        let (tx, rx) = mpsc::channel();
        for cz in -2..=2 {
            for cx in -2..=2 {
                self.chunk_pool.get_mut(cx, cz);
            }
        }
        let mut meshes = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                let chunk = self.chunk_pool.get(cx, cz);
                meshes.push((cx, cz, ChunkMesh::from_chunk_at(chunk, cx, cz)));
            }
        }
        let _ = tx.send(meshes);

        self.window = Some(window);
        self.gl = Some(gl);
        self.surface = Some(surface);
        self.context = Some(context);
        self.shader = Some(shader);
        self.crosshair = crosshair;
        self.crosshair_shader = crosshair_shader;
        self.texture = texture;
        self.mesh_rx = Some(rx);
        self.camera_ubo = camera_ubo;
        self.window.as_ref().unwrap().request_redraw();
        startup_log("6. First-frame render loop requested");
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.render(),
            WindowEvent::Resized(_size) => {
                if let (Some(window), Some(surface), Some(context)) =
                    (&self.window, &self.surface, &self.context)
                {
                    window.resize_surface(surface, context);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.mouse_captured {
                    if let Some(window) = &self.window {
                        let _ = window.set_cursor_grab(CursorGrabMode::Locked);
                        window.set_cursor_visible(false);
                        self.mouse_captured = true;
                    }
                } else if let Some(hit) = self.raycast() {
                    self.set_block_world(hit.3, hit.4, hit.5, 0);
                    self.rebuild_world_mesh();
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => {
                if self.mouse_captured {
                    if let Some(hit) = self.raycast() {
                        self.set_block_world(hit.0, hit.1, hit.2, self.selected_block);
                        self.rebuild_world_mesh();
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                if amount != 0.0 {
                    let index = (amount > 0.0) as i32 - (amount < 0.0) as i32;
                    let selected = [1u16, 2, 4, 7, 9, 12, 13, 14, 16];
                    let pos = selected
                        .iter()
                        .position(|&b| b == self.selected_block)
                        .unwrap_or(0) as i32;
                    self.selected_block = selected[((pos + index).rem_euclid(selected.len() as i32)) as usize];
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => {
                            if let Some(window) = &self.window {
                                let _ = window.set_cursor_grab(CursorGrabMode::None);
                                window.set_cursor_visible(true);
                                self.mouse_captured = false;
                            }
                        }
                        KeyCode::KeyW => self.keys[0] = pressed,
                        KeyCode::KeyA => self.keys[1] = pressed,
                        KeyCode::KeyS => self.keys[2] = pressed,
                        KeyCode::KeyD => self.keys[3] = pressed,
                        KeyCode::Space => self.space = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.shift = pressed,
                        KeyCode::Digit1 => self.selected_block = 1,
                        KeyCode::Digit2 => self.selected_block = 2,
                        KeyCode::Digit3 => self.selected_block = 4,
                        KeyCode::Digit4 => self.selected_block = 7,
                        KeyCode::Digit5 => self.selected_block = 9,
                        KeyCode::Digit6 => self.selected_block = 12,
                        KeyCode::Digit7 => self.selected_block = 13,
                        KeyCode::Digit8 => self.selected_block = 15,
                        KeyCode::Digit9 => self.selected_block = 16,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if !self.mouse_captured {
            return;
        }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.yaw += (dx as f32) * 0.002;
            self.pitch = (self.pitch - (dy as f32) * 0.002).clamp(-1.54, 1.54);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn combine_world_meshes(
    meshes: &[(i32, i32, ChunkMesh)],
) -> (Vec<[u32; 2]>, Vec<u32>, Vec<MegaDraw>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut draws = Vec::new();
    let mut vertex_base = 0i32;
    let mut index_offset = 0i32;
    for (_, _, mesh) in meshes {
        let count = mesh.indices.len() as i32;
        if count == 0 {
            continue;
        }
        draws.push(MegaDraw {
            count,
            byte_offset: index_offset * 4,
            base_vertex: vertex_base,
        });
        vertices.extend_from_slice(&mesh.vertices);
        indices.extend_from_slice(&mesh.indices);
        vertex_base += mesh.vertices.len() as i32;
        index_offset += count;
    }
    (vertices, indices, draws)
}

fn block_name(block: u16) -> &'static str {
    match block {
        1 => "Grass",
        2 => "Dirt",
        4 => "Stone",
        7 => "Oak Log",
        9 => "Oak Leaves",
        12 => "Coal Ore",
        13 => "Iron Ore",
        14 => "Gold Ore",
        15 => "Diamond Ore",
        16 => "Redstone Ore",
        _ => "Block",
    }
}

fn main() {
    if let Err(error) = init_logging() {
        report_fatal(&error);
        return;
    }
    std::panic::set_hook(Box::new(|panic| {
        let message = panic.to_string();
        startup_log(&format!("PANIC: {message}"));
        report_fatal(&message);
    }));
    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            report_fatal(&format!("failed to create event loop: {error}"));
            return;
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut engine = Engine::new();
    if let Err(error) = event_loop.run_app(&mut engine) {
        report_fatal(&format!("event loop failed: {error}"));
    }
}

const VERTEX_SHADER: &str = r#"#version 400 core
layout(location = 0) in uvec2 a_data0;
layout(location = 1) in uvec2 a_data1;
layout(std140) uniform Camera { mat4 u_mvp; };
out vec3 v_normal;
out vec2 v_uv;
flat out uint v_face;
flat out uint v_texture;
flat out float v_light;
void main() {
    uint word0 = a_data0.x;
    uint word1 = a_data1.y;
    uint x_encoded = (word0 >> 0u) & 255u;
    uint y = (word0 >> 8u) & 255u;
    uint z_encoded = (word0 >> 16u) & 255u;
    uint face = (word0 >> 24u) & 255u;
    uint w = (word1 >> 0u) & 255u;
    uint h = (word1 >> 8u) & 255u;
    uint texture_layer = (a_data1.y >> 16u) & 255u;
    uint light_u8 = (a_data1.y >> 24u) & 255u;
    uint corner = uint(gl_VertexID % 4);
    vec3 p = vec3(float(x_encoded) - 32.0, float(y), float(z_encoded) - 32.0);
    if (face == 0u || face == 1u) {
        p += (corner == 1u || corner == 2u) ? vec3(0.0,0.0,float(w)) : vec3(0.0);
        p += (corner == 2u || corner == 3u) ? vec3(0.0,float(h),0.0) : vec3(0.0);
    } else if (face == 2u || face == 3u) {
        p += (corner == 1u || corner == 2u) ? vec3(float(w),0.0,0.0) : vec3(0.0);
        p += (corner == 2u || corner == 3u) ? vec3(0.0,0.0,float(h)) : vec3(0.0);
    } else {
        p += (corner == 1u || corner == 2u) ? vec3(float(w),0.0,0.0) : vec3(0.0);
        p += (corner == 2u || corner == 3u) ? vec3(0.0,float(h),0.0) : vec3(0.0);
    }
    v_normal = face == 0u ? vec3(1,0,0) : face == 1u ? vec3(-1,0,0) : face == 2u ? vec3(0,1,0) : face == 3u ? vec3(0,-1,0) : face == 4u ? vec3(0,0,1) : vec3(0,0,-1);
    float u = (corner == 1u || corner == 2u) ? float(w) : 0.0;
    float v = (corner >= 2u) ? float(h) : 0.0;
    v_uv = vec2(u, v);
    v_face = face;
    v_texture = texture_layer;
    v_light = float(light_u8) / 255.0;
    gl_Position = u_mvp * vec4(p, 1.0);
}
"#;

const FRAGMENT_SHADER: &str = r#"#version 400 core
in vec3 v_normal;
in vec2 v_uv;
flat in uint v_texture;
flat in float v_light;
uniform sampler2DArray u_textures;
out vec4 frag_color;
void main() {
    vec4 tex = texture(u_textures, vec3(v_uv, float(v_texture)));
    frag_color = vec4(tex.rgb * max(v_light, 0.65), tex.a);
}
"#;

const CROSSHAIR_SHADER: &str = r#"#version 400 core
layout(location = 0) in vec2 a_pos;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"#;

const CROSSHAIR_FRAGMENT: &str = r#"#version 400 core
out vec4 frag_color;
void main() {
    frag_color = vec4(1.0, 1.0, 1.0, 0.95);
}
"#;

const CUBE_VERTICES: [f32; 144] = [
    -0.5, -0.5, 0.5, 0.0, 0.0, 1.0, 0.5, -0.5, 0.5, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.0, 0.0, 1.0,
    -0.5, 0.5, 0.5, 0.0, 0.0, 1.0, 0.5, -0.5, -0.5, 0.0, 0.0, -1.0, -0.5, -0.5, -0.5, 0.0, 0.0,
    -1.0, -0.5, 0.5, -0.5, 0.0, 0.0, -1.0, 0.5, 0.5, -0.5, 0.0, 0.0, -1.0, -0.5, -0.5, -0.5, -1.0,
    0.0, 0.0, -0.5, -0.5, 0.5, -1.0, 0.0, 0.0, -0.5, 0.5, 0.5, -1.0, 0.0, 0.0, -0.5, 0.5, -0.5,
    -1.0, 0.0, 0.0, 0.5, -0.5, 0.5, 1.0, 0.0, 0.0, 0.5, -0.5, -0.5, 1.0, 0.0, 0.0, 0.5, 0.5, -0.5,
    1.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 0.0, 0.0, -0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.0,
    1.0, 0.0, 0.5, 0.5, -0.5, 0.0, 1.0, 0.0, -0.5, 0.5, -0.5, 0.0, 1.0, 0.0, -0.5, -0.5, -0.5, 0.0,
    -1.0, 0.0, 0.5, -0.5, -0.5, 0.0, -1.0, 0.0, 0.5, -0.5, 0.5, 0.0, -1.0, 0.0, -0.5, -0.5, 0.5,
    0.0, -1.0, 0.0,
];
const CUBE_INDICES: [u32; 36] = [
    0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15, 16, 17, 18,
    16, 18, 19, 20, 21, 22, 20, 22, 23,
];
