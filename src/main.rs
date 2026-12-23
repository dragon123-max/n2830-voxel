mod gl_backend;

use gl_backend::{MegaBuffer, ShaderProgram, Texture2DArray};
use glam::{Mat4, Vec3};
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{ContextApi, ContextAttributesBuilder, GlProfile, NotCurrentGlContext, Version};
use glutin::display::GetGlDisplay;
use glutin::prelude::*;
use glutin::surface::{SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use glutin_winit::{DisplayBuilder, GlWindow};
use raw_window_handle::HasWindowHandle;
use glow::HasContext;
use std::ffi::CString;
use std::sync::Arc;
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
    cube: Option<MegaBuffer>,
    _texture: Option<Texture2DArray>,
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
            window: None, gl: None, surface: None, context: None, shader: None, cube: None,
            _texture: None, camera_pos: Vec3::new(0.0, 0.0, 4.0), yaw: 0.0, pitch: 0.0,
            keys: [false; 4], space: false, shift: false, mouse_captured: false,
            last_frame: Instant::now(), fps_start: Instant::now(), fps_frames: 0,
        }
    }

    fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.cos() * self.pitch.cos(), self.pitch.sin(), self.yaw.sin() * self.pitch.cos())
    }

    fn update_camera(&mut self, dt: f32) {
        let forward = self.forward();
        let right = Vec3::new(-forward.z, 0.0, forward.x).normalize_or_zero();
        let mut motion = Vec3::ZERO;
        if self.keys[0] { motion += forward; }
        if self.keys[1] { motion -= right; }
        if self.keys[2] { motion -= forward; }
        if self.keys[3] { motion += right; }
        if self.space { motion.y += 1.0; }
        if self.shift { motion.y -= 1.0; }
        if motion != Vec3::ZERO { self.camera_pos += motion.normalize() * 3.0 * dt; }
    }

    fn render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.update_camera(dt);
        let Some(window) = &self.window else { return; };
        let Some(gl) = &self.gl else { return; };
        let Some(surface) = &self.surface else { return; };
        let Some(context) = &self.context else { return; };

        let size = window.inner_size();
        if size.width == 0 || size.height == 0 { return; }
        unsafe {
            gl.viewport(0, 0, size.width as i32, size.height as i32);
            gl.clear_color(0.08, 0.10, 0.14, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        }
        let forward = self.forward();
        let view = Mat4::look_to_rh(self.camera_pos, forward, Vec3::Y);
        let aspect = size.width as f32 / size.height as f32;
        let projection = Mat4::perspective_rh_gl(60.0_f32.to_radians(), aspect, 0.1, 100.0);
        if let Some(shader) = &self.shader {
            shader.use_program();
            let mvp = projection * view;
            shader.uniform_matrix4("u_mvp", &mvp.to_cols_array());
            if let Some(cube) = &self.cube { cube.bind(); cube.draw_elements(); }
        }
        let _ = surface.swap_buffers(context);

        self.fps_frames += 1;
        let elapsed = self.fps_start.elapsed();
        if elapsed.as_secs_f32() >= 0.5 {
            let fps = self.fps_frames as f32 / elapsed.as_secs_f32();
            let version = unsafe { gl.get_parameter_string(glow::VERSION) };
            let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
            window.set_title(&format!("N2830 Voxel | {renderer} | GL {version} | FPS: {fps:.1}"));
            self.fps_frames = 0;
            self.fps_start = Instant::now();
        }
    }
}

impl ApplicationHandler for Engine {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() { return; }
        let template = ConfigTemplateBuilder::new().with_alpha_size(8).with_depth_size(24);
        let attributes = Window::default_attributes()
            .with_title("N2830 Voxel")
            .with_inner_size(LogicalSize::new(960, 540));
        let display_builder = DisplayBuilder::new().with_window_attributes(Some(attributes));
        let (window, gl_config) = display_builder
            .build(event_loop, template, |mut configs| configs.next().expect("no OpenGL config"))
            .expect("failed to create window/OpenGL display");
        let window = window.expect("window not created");

        let raw_window = window.window_handle().ok().map(|h| h.as_raw());
        let context_attributes = ContextAttributesBuilder::new()
            .with_profile(GlProfile::Core)
            .with_context_api(ContextApi::OpenGl(Some(Version::new(4, 0))))
            .build(raw_window);
        let not_current = unsafe { gl_config.display().create_context(&gl_config, &context_attributes) }
            .expect("failed to create OpenGL 4.0 Core context");
        let surface_attributes = window.build_surface_attributes(SurfaceAttributesBuilder::<WindowSurface>::new())
            .expect("failed to build surface attributes");
        let surface = unsafe { gl_config.display().create_window_surface(&gl_config, &surface_attributes) }
            .expect("failed to create window surface");
        let context = not_current.make_current(&surface).expect("failed to make context current");
        let _ = surface.set_swap_interval(&context, SwapInterval::DontWait);

        let display = gl_config.display();
        let gl = Arc::new(unsafe { glow::Context::from_loader_function(|symbol| {
            let symbol = CString::new(symbol).unwrap();
            display.get_proc_address(&symbol)
        }) });
        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
        }

        let shader = ShaderProgram::from_sources(&gl, VERTEX_SHADER, FRAGMENT_SHADER)
            .unwrap_or_else(|error| panic!("{error}"));
        let multi_draw = display
            .get_proc_address(c"glMultiDrawElementsBaseVertex")
            .cast::<gl_backend::GlMultiDrawElementsBaseVertex>();
        let cube = MegaBuffer::from_vertices_and_indices(
            &gl,
            &CUBE_VERTICES,
            &CUBE_INDICES,
            24,
            (!multi_draw.is_null()).then(|| unsafe { std::mem::transmute(multi_draw) }),
        )
            .expect("failed to create cube buffer");
        let texture = Texture2DArray::new(&gl, 1, 1, 1).ok();

        self.window = Some(window);
        self.gl = Some(gl);
        self.surface = Some(surface);
        self.context = Some(context);
        self.shader = Some(shader);
        self.cube = Some(cube);
        self._texture = texture;
        self.window.as_ref().unwrap().request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _window_id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.render(),
            WindowEvent::Resized(_size) => {
                if let (Some(window), Some(surface), Some(context)) = (&self.window, &self.surface, &self.context) {
                    window.resize_surface(surface, context);
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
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
                        KeyCode::Escape => if let Some(window) = &self.window {
                            let _ = window.set_cursor_grab(CursorGrabMode::None);
                            window.set_cursor_visible(true);
                            self.mouse_captured = false;
                        },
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

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _device_id: winit::event::DeviceId, event: DeviceEvent) {
        if !self.mouse_captured { return; }
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.yaw -= (dx as f32) * 0.002;
            self.pitch = (self.pitch - (dy as f32) * 0.002).clamp(-1.54, 1.54);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window { window.request_redraw(); }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut engine = Engine::new();
    event_loop.run_app(&mut engine).expect("event loop failed");
}

const VERTEX_SHADER: &str = r#"#version 400 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
uniform mat4 u_mvp;
out vec3 v_normal;
void main() {
    v_normal = a_normal;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}
"#;

const FRAGMENT_SHADER: &str = r#"#version 400 core
in vec3 v_normal;
out vec4 frag_color;
void main() {
    vec3 light = normalize(vec3(0.4, 0.8, 0.6));
    float diffuse = 0.35 + 0.65 * max(dot(normalize(v_normal), light), 0.0);
    frag_color = vec4(vec3(0.35, 0.65, 0.95) * diffuse, 1.0);
}
"#;

const CUBE_VERTICES: [f32; 144] = [
    -0.5,-0.5, 0.5, 0.0,0.0,1.0,  0.5,-0.5, 0.5, 0.0,0.0,1.0,  0.5, 0.5, 0.5, 0.0,0.0,1.0, -0.5, 0.5, 0.5, 0.0,0.0,1.0,
     0.5,-0.5,-0.5, 0.0,0.0,-1.0, -0.5,-0.5,-0.5, 0.0,0.0,-1.0, -0.5, 0.5,-0.5, 0.0,0.0,-1.0,  0.5, 0.5,-0.5, 0.0,0.0,-1.0,
    -0.5,-0.5,-0.5,-1.0,0.0,0.0, -0.5,-0.5, 0.5,-1.0,0.0,0.0, -0.5, 0.5, 0.5,-1.0,0.0,0.0, -0.5, 0.5,-0.5,-1.0,0.0,0.0,
     0.5,-0.5, 0.5, 1.0,0.0,0.0,  0.5,-0.5,-0.5, 1.0,0.0,0.0,  0.5, 0.5,-0.5, 1.0,0.0,0.0,  0.5, 0.5, 0.5, 1.0,0.0,0.0,
    -0.5, 0.5, 0.5, 0.0,1.0,0.0,  0.5, 0.5, 0.5, 0.0,1.0,0.0,  0.5, 0.5,-0.5, 0.0,1.0,0.0, -0.5, 0.5,-0.5, 0.0,1.0,0.0,
    -0.5,-0.5,-0.5, 0.0,-1.0,0.0,  0.5,-0.5,-0.5, 0.0,-1.0,0.0,  0.5,-0.5, 0.5, 0.0,-1.0,0.0, -0.5,-0.5, 0.5, 0.0,-1.0,0.0,
];
const CUBE_INDICES: [u32; 36] = [
0,1,2,0,2,3, 4,5,6,4,6,7, 8,9,10,8,10,11,
12,13,14,12,14,15, 16,17,18,16,18,19, 20,21,22,20,22,23,
];
