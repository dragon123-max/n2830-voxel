mod chunk;
mod gl_backend;
mod mc_assets;

use crate::chunk::{Chunk, ChunkMesh};
use gl_backend::{PackedMegaBuffer, ShaderProgram, Texture2DArray, UniformBuffer};
use glam::{Mat4, Vec3};
use glow::HasContext;
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{
    ContextApi, ContextAttributesBuilder, GlProfile, NotCurrentGlContext, Version,
};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use glutin_winit::{DisplayBuilder, GlWindow};
use raw_window_handle::HasWindowHandle;
use std::ffi::c_void;
use std::ffi::CString;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct Engine {
    window: Option<Window>,
    gl: Option<Arc<glow::Context>>,
    surface: Option<glutin::surface::Surface<WindowSurface>>,
    context: Option<glutin::context::PossiblyCurrentContext>,
    shader: Option<ShaderProgram>,
    packed: Option<PackedMegaBuffer>,
    texture: Option<Texture2DArray>,
    mesh_rx: Option<mpsc::Receiver<ChunkMesh>>,
    raw_multi_draw: Option<gl_backend::GlMultiDrawElementsBaseVertex>,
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
            raw_multi_draw: None,
            camera_ubo: None,
            camera_pos: Vec3::new(0.0, 20.0, 40.0),
            yaw: 0.0,
            pitch: 0.0,
            keys: [false; 4],
            space: false,
            shift: false,
            mouse_captured: false,
            last_frame: Instant::now(),
            fps_start: Instant::now(),
            fps_frames: 0,
        }
    }

    fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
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
            gl.clear_color(0.08, 0.10, 0.14, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        }
        let forward = self.forward();
        let view = Mat4::look_to_rh(self.camera_pos, forward, Vec3::Y);
        let aspect = size.width as f32 / size.height as f32;
        let projection = Mat4::perspective_rh_gl(60.0_f32.to_radians(), aspect, 0.1, 100.0);
        if self.packed.is_none() {
            if let Some(mesh) = self.mesh_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
                self.packed = PackedMegaBuffer::new(gl, &mesh.vertices, &mesh.indices).ok();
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
            shader.uniform_int("u_textures", 0);
            if let Some(texture) = &self.texture {
                texture.bind(0);
            }
            if let Some(packed) = &self.packed {
                packed.bind();
                if let Some(multi_draw) = self.raw_multi_draw {
                    let count = packed.index_count();
                    let counts = [count];
                    let offsets = [std::ptr::null::<c_void>()];
                    let base_vertices = [0i32];
                    unsafe {
                        multi_draw(
                            glow::TRIANGLES,
                            counts.as_ptr(),
                            glow::UNSIGNED_INT,
                            offsets.as_ptr(),
                            1,
                            base_vertices.as_ptr(),
                        );
                    }
                } else {
                    packed.draw();
                }
            }
        }
        let _ = surface.swap_buffers(context);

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
            window.set_title(&format!("N2830 Voxel | {renderer} | GL {version} | FPS: {fps:.1} | chunks: {} | triangles: {triangles}", usize::from(self.packed.is_some())));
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
        let template = ConfigTemplateBuilder::new()
            .with_alpha_size(8)
            .with_depth_size(24);
        let attributes = Window::default_attributes()
            .with_title("N2830 Voxel")
            .with_inner_size(LogicalSize::new(960, 540));
        let display_builder = DisplayBuilder::new().with_window_attributes(Some(attributes));
        let (window, gl_config) = display_builder
            .build(event_loop, template, |mut configs| {
                configs.next().expect("no OpenGL config")
            })
            .expect("failed to create window/OpenGL display");
        let window = window.expect("window not created");

        let raw_window = window.window_handle().ok().map(|h| h.as_raw());
        let context_attributes = ContextAttributesBuilder::new()
            .with_profile(GlProfile::Core)
            .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 0))))
            .build(raw_window);
        let not_current = unsafe {
            gl_config
                .display()
                .create_context(&gl_config, &context_attributes)
        }
        .expect("failed to create OpenGL 4.0 Core context");
        let surface_attributes = window
            .build_surface_attributes(SurfaceAttributesBuilder::<WindowSurface>::new())
            .expect("failed to build surface attributes");
        let surface = unsafe {
            gl_config
                .display()
                .create_window_surface(&gl_config, &surface_attributes)
        }
        .expect("failed to create window surface");
        let context = not_current
            .make_current(&surface)
            .expect("failed to make context current");
        let _ = surface.set_swap_interval(&context, SwapInterval::DontWait);

        let display = gl_config.display();
        let gl = Arc::new(unsafe {
            glow::Context::from_loader_function(|symbol| {
                let symbol = CString::new(symbol).unwrap();
                display.get_proc_address(&symbol)
            })
        });
        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
        }

        let shader = ShaderProgram::from_sources(&gl, VERTEX_SHADER, FRAGMENT_SHADER)
            .unwrap_or_else(|error| panic!("{error}"));
        shader.uniform_block_binding("Camera", 0);
        let camera_ubo = UniformBuffer::new(&gl, 0, 64).ok();
        let multi_draw = display
            .get_proc_address(
                CString::new("glMultiDrawElementsBaseVertex")
                    .unwrap()
                    .as_c_str(),
            )
            .cast::<gl_backend::GlMultiDrawElementsBaseVertex>();
        let raw_multi_draw = (!multi_draw.is_null()).then(|| unsafe { *multi_draw });

        let texture_set = mc_assets::load();
        let texture = Texture2DArray::new(&gl, 16, 16, texture_set.layers.len() as i32).ok();
        if let Some(texture) = &texture {
            let layers: Vec<&[u8]> = texture_set
                .layers
                .iter()
                .map(|layer| layer.as_slice())
                .collect();
            texture
                .upload_rgba8(16, 16, layers.len() as i32, &layers)
                .ok();
        }
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let chunk = Chunk::generate(0, 0);
            let mesh = ChunkMesh::from_chunk(&chunk);
            let _ = tx.send(mesh);
        });

        self.window = Some(window);
        self.gl = Some(gl);
        self.surface = Some(surface);
        self.context = Some(context);
        self.shader = Some(shader);
        self.texture = texture;
        self.mesh_rx = Some(rx);
        self.raw_multi_draw = raw_multi_draw;
        self.camera_ubo = camera_ubo;
        self.window.as_ref().unwrap().request_redraw();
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
                if let Some(window) = &self.window {
                    let _ = window.set_cursor_grab(CursorGrabMode::Locked);
                    window.set_cursor_visible(false);
                    self.mouse_captured = true;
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
            self.yaw -= (dx as f32) * 0.002;
            self.pitch = (self.pitch - (dy as f32) * 0.002).clamp(-1.54, 1.54);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut engine = Engine::new();
    event_loop.run_app(&mut engine).expect("event loop failed");
}

const VERTEX_SHADER: &str = r#"#version 400 core
layout(location = 0) in uint a_data0;
layout(location = 1) in uint a_data1;
layout(std140, binding = 0) uniform Camera { mat4 u_mvp; };
out vec3 v_normal;
out vec2 v_uv;
flat out uint v_face;
flat out uint v_texture;
void main() {
    uint x = a_data0 & 31u;
    uint y = (a_data0 >> 5u) & 127u;
    uint z = (a_data0 >> 12u) & 31u;
    uint face = a_data1 & 7u;
    uint w = (a_data1 >> 3u) & 31u;
    uint h = (a_data1 >> 8u) & 255u;
    uint corner = uint(gl_VertexID % 4);
    vec3 p = vec3(float(x), float(y), float(z));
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
    v_uv = vec2(corner == 1u || corner == 2u ? 1.0 : 0.0, corner >= 2u ? 1.0 : 0.0);
    v_face = face;
    v_texture = (a_data1 >> 16u) & 255u;
    gl_Position = u_mvp * vec4(p, 1.0);
}
"#;

const FRAGMENT_SHADER: &str = r#"#version 400 core
in vec3 v_normal;
in vec2 v_uv;
flat in uint v_texture;
uniform sampler2DArray u_textures;
out vec4 frag_color;
void main() {
    vec3 light = normalize(vec3(0.4, 0.8, 0.6));
    float diffuse = 0.35 + 0.65 * max(dot(normalize(v_normal), light), 0.0);
    vec4 tex = texture(u_textures, vec3(v_uv, float(v_texture)));
    frag_color = vec4(tex.rgb * diffuse, tex.a);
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
