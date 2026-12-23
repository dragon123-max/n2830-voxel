#![allow(dead_code)]

use glow::{
    Context, HasContext, NativeBuffer, NativeProgram, NativeShader, NativeTexture,
    NativeVertexArray,
};
use std::sync::Arc;

pub struct ShaderProgram {
    gl: Arc<Context>,
    pub program: NativeProgram,
}

impl ShaderProgram {
    pub fn from_sources(
        gl: &Arc<Context>,
        vertex_source: &str,
        fragment_source: &str,
    ) -> Result<Self, String> {
        unsafe {
            let vertex = compile_shader(gl, glow::VERTEX_SHADER, vertex_source)?;
            let fragment = compile_shader(gl, glow::FRAGMENT_SHADER, fragment_source)?;
            let program = gl.create_program().map_err(|e| e.to_string())?;
            gl.attach_shader(program, vertex);
            gl.attach_shader(program, fragment);
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                let log = gl.get_program_info_log(program);
                gl.delete_shader(vertex);
                gl.delete_shader(fragment);
                gl.delete_program(program);
                return Err(format!("Shader link failed: {log}"));
            }
            gl.delete_shader(vertex);
            gl.delete_shader(fragment);
            Ok(Self {
                gl: gl.clone(),
                program,
            })
        }
    }

    pub fn use_program(&self) {
        unsafe {
            self.gl.use_program(Some(self.program));
        }
    }
    pub fn uniform_matrix4(&self, name: &str, value: &[f32; 16]) {
        unsafe {
            let location = self.gl.get_uniform_location(self.program, name);
            self.gl
                .uniform_matrix_4_f32_slice(location.as_ref(), false, value);
        }
    }

    pub fn uniform_int(&self, name: &str, value: i32) {
        unsafe {
            let location = self.gl.get_uniform_location(self.program, name);
            self.gl.uniform_1_i32(location.as_ref(), value);
        }
    }

    pub fn uniform_texture(&self, name: &str, texture_unit: i32) {
        unsafe {
            if let Some(location) = self.gl.get_uniform_location(self.program, name) {
                self.gl.uniform_1_i32(Some(&location), texture_unit);
            }
        }
    }

    pub fn uniform_block_binding(&self, name: &str, binding: u32) {
        unsafe {
            if let Some(index) = self.gl.get_uniform_block_index(self.program, name) {
                self.gl.uniform_block_binding(self.program, index, binding);
            }
        }
    }
}

impl Drop for ShaderProgram {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_program(self.program);
        }
    }
}

unsafe fn compile_shader(
    gl: &Arc<Context>,
    shader_type: u32,
    source: &str,
) -> Result<NativeShader, String> {
    let shader = gl.create_shader(shader_type).map_err(|e| e.to_string())?;
    gl.shader_source(shader, source);
    gl.compile_shader(shader);
    if gl.get_shader_compile_status(shader) {
        Ok(shader)
    } else {
        let log = gl.get_shader_info_log(shader);
        gl.delete_shader(shader);
        Err(format!("Shader compile failed: {log}"))
    }
}

pub struct MegaBuffer {
    gl: Arc<Context>,
    vao: NativeVertexArray,
    vbo: NativeBuffer,
    ebo: NativeBuffer,
    index_count: i32,
}

impl MegaBuffer {
    pub fn from_vertices_and_indices(
        gl: &Arc<Context>,
        vertices: &[f32],
        indices: &[u32],
        stride: i32,
    ) -> Result<Self, String> {
        unsafe {
            let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            let vertex_bytes = vertices.align_to::<u8>().1;
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, vertex_bytes, glow::STATIC_DRAW);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            let index_bytes = indices.align_to::<u8>().1;
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, index_bytes, glow::STATIC_DRAW);

            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.bind_vertex_array(None);
            Ok(Self {
                gl: gl.clone(),
                vao,
                vbo,
                ebo,
                index_count: indices.len() as i32,
            })
        }
    }

    pub fn bind(&self) {
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
        }
    }

    pub fn draw_elements(&self) {
        unsafe {
            self.gl
                .draw_elements(glow::TRIANGLES, self.index_count, glow::UNSIGNED_INT, 0);
        }
    }

    pub fn draw(&self, chunks: &[MegaDraw]) {
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl
                .bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
            for chunk in chunks {
                self.gl.draw_elements_base_vertex(
                    glow::TRIANGLES,
                    chunk.count,
                    glow::UNSIGNED_INT,
                    chunk.byte_offset,
                    chunk.base_vertex,
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct MegaDraw {
    pub count: i32,
    pub byte_offset: i32,
    pub base_vertex: i32,
}

impl Drop for MegaBuffer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.vbo);
            self.gl.delete_buffer(self.ebo);
        }
    }
}

pub struct PackedMegaBuffer {
    gl: Arc<Context>,
    vao: NativeVertexArray,
    vbo: NativeBuffer,
    ebo: NativeBuffer,
    index_count: i32,
}

impl PackedMegaBuffer {
    pub fn new(gl: &Arc<Context>, vertices: &[u32], indices: &[u32]) -> Result<Self, String> {
        const INITIAL_BUFFER_BYTES: i32 = 16 * 1024 * 1024;
        let vertex_byte_len = vertices.len() * std::mem::size_of::<u32>();
        let index_byte_len = indices.len() * std::mem::size_of::<u32>();
        if vertex_byte_len > INITIAL_BUFFER_BYTES as usize
            || index_byte_len > INITIAL_BUFFER_BYTES as usize
        {
            return Err(format!(
                "initial MegaBuffer mesh exceeds 16 MiB per buffer (vertex {}, index {})",
                vertex_byte_len,
                index_byte_len
            ));
        }
        unsafe {
            let vertex_bytes = std::slice::from_raw_parts(
                vertices.as_ptr().cast::<u8>(),
                vertex_byte_len,
            );
            let index_bytes =
                std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), index_byte_len);
            let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
            let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
            let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_size(glow::ARRAY_BUFFER, INITIAL_BUFFER_BYTES, glow::STATIC_DRAW);
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, vertex_bytes);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_size(glow::ELEMENT_ARRAY_BUFFER, INITIAL_BUFFER_BYTES, glow::STATIC_DRAW);
            gl.buffer_sub_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, 0, index_bytes);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_i32(0, 1, glow::UNSIGNED_INT, 8, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_i32(1, 1, glow::UNSIGNED_INT, 8, 4);
            gl.bind_vertex_array(None);
            let error = gl.get_error();
            if error != glow::NO_ERROR {
                gl.delete_vertex_array(vao);
                gl.delete_buffer(vbo);
                gl.delete_buffer(ebo);
                return Err(format!("MegaBuffer OpenGL error 0x{error:x}"));
            }
            Ok(Self {
                gl: gl.clone(),
                vao,
                vbo,
                ebo,
                index_count: indices.len() as i32,
            })
        }
    }

    pub fn bind(&self) {
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
        }
    }
    pub fn draw(&self, chunks: &[MegaDraw]) {
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl
                .bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
            for chunk in chunks {
                self.gl.draw_elements_base_vertex(
                    glow::TRIANGLES,
                    chunk.count,
                    glow::UNSIGNED_INT,
                    chunk.byte_offset,
                    chunk.base_vertex,
                );
            }
        }
    }
    pub fn index_count(&self) -> i32 {
        self.index_count
    }
}

impl Drop for PackedMegaBuffer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.vbo);
            self.gl.delete_buffer(self.ebo);
        }
    }
}

pub struct UniformBuffer {
    gl: Arc<Context>,
    buffer: NativeBuffer,
    binding: u32,
}

impl UniformBuffer {
    pub fn new(gl: &Arc<Context>, binding: u32, size: usize) -> Result<Self, String> {
        unsafe {
            let buffer = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(buffer));
            gl.buffer_data_size(glow::UNIFORM_BUFFER, size as i32, glow::DYNAMIC_DRAW);
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, binding, Some(buffer));
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
            Ok(Self {
                gl: gl.clone(),
                buffer,
                binding,
            })
        }
    }

    pub fn update(&self, data: &[u8]) {
        unsafe {
            self.gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.buffer));
            self.gl
                .buffer_sub_data_u8_slice(glow::UNIFORM_BUFFER, 0, data);
            self.gl
                .bind_buffer_base(glow::UNIFORM_BUFFER, self.binding, Some(self.buffer));
        }
    }
}

impl Drop for UniformBuffer {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_buffer(self.buffer);
        }
    }
}

pub struct Texture2DArray {
    gl: Arc<Context>,
    texture: NativeTexture,
}

impl Texture2DArray {
    pub fn new(gl: &Arc<Context>, width: i32, height: i32, depth: i32) -> Result<Self, String> {
        unsafe {
            let texture = gl.create_texture().map_err(|e| e.to_string())?;
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(texture));
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_WRAP_S,
                glow::REPEAT as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D_ARRAY,
                glow::TEXTURE_WRAP_T,
                glow::REPEAT as i32,
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_storage_3d(glow::TEXTURE_2D_ARRAY, 1, glow::RGBA8, width, height, depth);
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
            Ok(Self {
                gl: gl.clone(),
                texture,
            })
        }
    }

    pub fn bind(&self, unit: u32) {
        unsafe {
            self.gl.active_texture(glow::TEXTURE0 + unit);
            self.gl
                .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
        }
    }

    pub fn upload_rgba8(
        &self,
        width: i32,
        height: i32,
        depth: i32,
        layers: &[&[u8]],
        names: &[String],
    ) -> Result<(), String> {
        unsafe {
            self.gl
                .bind_texture(glow::TEXTURE_2D_ARRAY, Some(self.texture));
            if layers.len() != names.len() {
                return Err(format!(
                    "texture upload: {} layers but {} names",
                    layers.len(),
                    names.len()
                ));
            }
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            self.gl
                .tex_storage_3d(glow::TEXTURE_2D_ARRAY, 1, glow::RGBA8, width, height, depth);
            for (index, pixels) in layers.iter().enumerate() {
                let expected_bytes = (width * height * 4) as usize;
                if pixels.len() != expected_bytes {
                    let name = names.get(index).map(String::as_str).unwrap_or("<unknown>");
                    self.gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
                    return Err(format!(
                        "texture upload: layer '{name}' has {} bytes instead of {expected_bytes}",
                        pixels.len()
                    ));
                }
                self.gl.tex_sub_image_3d(
                    glow::TEXTURE_2D_ARRAY,
                    0,
                    0,
                    0,
                    index as i32,
                    width,
                    height,
                    1,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(pixels),
                );
                let error = self.gl.get_error();
                if error != glow::NO_ERROR {
                    let name = names
                        .get(index)
                        .map(String::as_str)
                        .unwrap_or("<unknown>");
                    eprintln!(
                        "texture upload: layer '{name}' OpenGL error 0x{error:x}"
                    );
                    self.gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
                    return Err(format!(
                        "texture upload: layer '{name}' OpenGL error 0x{error:x}"
                    ));
                }
            }
            self.gl.bind_texture(glow::TEXTURE_2D_ARRAY, None);
        }
        Ok(())
    }
}

impl Drop for Texture2DArray {
    fn drop(&mut self) {
        unsafe {
            self.gl.delete_texture(self.texture);
        }
    }
}
