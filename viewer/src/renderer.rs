//! Drawing the bodies to a window with Vulkan, with the shapes built on the GPU.
//!
//! This is a deliberately small renderer built on the raw `ash` bindings. It uses one render pass
//! with a multisampled colour attachment that is resolved into the swapchain image, three graphics
//! pipelines and two frames in flight. The pipelines draw patches through tessellation shaders:
//! the segments of the trails, the dots and the velocity arrows. The shaders read the bodies'
//! state from a storage buffer that each frame has, which grows when a frame needs more room, and
//! the frame's parameters are push constants. The shaders are the rust-gpu module in `shader.spv`,
//! which is built from `viewer/shader`.
//!
//! The renderer asks the loader for Vulkan 1.2, because the shader module targets
//! `spirv-unknown-vulkan1.2`, which uses the Vulkan memory model. That model is core in Vulkan 1.2,
//! and the device must support it, which device selection checks. It is then enabled on the device
//! through `vulkanMemoryModel`. The tessellation stages also need the `tessellationShader` feature,
//! which is checked and enabled in the same way.
//!
//! The tessellation level built-ins need the `Patch` decoration, which rust-gpu cannot emit, so
//! the words of `shader.spv` are patched by [`decorate_patch_levels`] before the shader module is
//! created.

use std::error::Error;
use std::ffi::{c_char, c_void, CStr};
use std::io::Cursor;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use ash::{ext, khr, vk, Device, Entry, Instance};
use gravity_viewer_shader::{
    body_floats, Params, ARROW_PATCHES, BODY_PATCH_POINTS, TRAIL_PATCH_POINTS,
};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle};
use winit::dpi::PhysicalSize;
use winit::window::Window;

use crate::spirv::decorate_patch_levels;

/// The Vulkan API version requested for the instance and required of the device.
///
/// This matches the SPIR-V target the shader is compiled for, `spirv-unknown-vulkan1.2`.
const API_VERSION: u32 = vk::API_VERSION_1_2;

/// The number of frames the CPU may prepare while the GPU is still drawing earlier ones.
const MAX_FRAMES_IN_FLIGHT: usize = 2;

/// The compiled rust-gpu shader module, with the entry points of the trails, dots and arrows, and
/// the fragment shader.
const SHADER_SPV: &[u8] = include_bytes!("shader.spv");

/// The name of the Khronos validation layer, which is used in debug builds when installed.
const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

/// The name of the instance extension that lets a loader enumerate portability drivers.
const PORTABILITY_ENUMERATION: &CStr = c"VK_KHR_portability_enumeration";

/// The name of the device extension that portability drivers, such as MoltenVK, require.
const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";

/// The smallest body buffer allocated, in bytes.
const MIN_BODY_BUFFER_BYTES: u64 = 4096;

/// The sample counts preferred for the multisampled colour attachment, highest first.
const SAMPLE_COUNTS: [vk::SampleCountFlags; 7] = [
    vk::SampleCountFlags::TYPE_64,
    vk::SampleCountFlags::TYPE_32,
    vk::SampleCountFlags::TYPE_16,
    vk::SampleCountFlags::TYPE_8,
    vk::SampleCountFlags::TYPE_4,
    vk::SampleCountFlags::TYPE_2,
    vk::SampleCountFlags::TYPE_1,
];

/// The sample count used when 4x multisampling is available.
const PREFERRED_SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

/// A storage buffer of body data for one frame in flight: host-visible and coherent, and kept
/// mapped.
struct BodyBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The size of the buffer in bytes, which the frame's descriptor set covers.
    capacity: u64,
    /// The address of the mapped allocation.
    mapped: *mut c_void,
}

/// The per-frame resources. Two of these exist, so the CPU can record one frame while the GPU
/// draws the other.
struct Frame {
    /// Signalled when the swapchain image for this frame is ready to be drawn to.
    image_available: vk::Semaphore,
    /// Signalled when the GPU has finished this frame's commands, so the CPU may reuse them.
    in_flight: vk::Fence,
    command_buffer: vk::CommandBuffer,
    /// The body data for this frame, created when the frame first needs it or when it must grow.
    bodies: Option<BodyBuffer>,
    /// The descriptor set that binds `bodies` at binding 0 for the shaders.
    descriptor_set: vk::DescriptorSet,
}

/// The number of vertices to draw for each kind of shape in one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrawCounts {
    /// [`TRAIL_PATCH_POINTS`] for each segment of each body's trail.
    trails: u32,
    /// One for each body.
    dots: u32,
    /// [`ARROW_PATCHES`] for each body, its shaft and its head.
    arrows: u32,
}

/// The graphics pipelines for the three kinds of shape. They share a layout and a shader module.
struct Pipelines {
    trails: vk::Pipeline,
    dots: vk::Pipeline,
    arrows: vk::Pipeline,
}

/// The multisampled colour image that is resolved into each swapchain image.
struct ColorTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

/// The debug messenger that prints validation messages to stderr.
struct DebugMessenger {
    loader: ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

/// A physical device that can draw to the window, and the queue families it uses.
struct DeviceChoice {
    physical: vk::PhysicalDevice,
    graphics_family: u32,
    present_family: u32,
    portability: bool,
}

/// Draws the trails, dots and arrows of bodies to a window with Vulkan.
///
/// Create one with [`Renderer::new`], tell it about window size changes with [`Renderer::resize`]
/// and draw a frame with [`Renderer::draw`]. Dropping it waits for the GPU to finish and frees
/// every Vulkan object it created.
pub struct Renderer {
    physical: vk::PhysicalDevice,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    graphics_family: u32,
    present_family: u32,
    graphics_queue: vk::Queue,
    present_queue: vk::Queue,
    surface_format: vk::SurfaceFormatKHR,
    samples: vk::SampleCountFlags,
    /// The colour the window is cleared to before the bodies are drawn, in linear RGB. The alpha
    /// is always 1.
    clear_color: [f32; 3],
    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    views: Vec<vk::ImageView>,
    color: Option<ColorTarget>,
    framebuffers: Vec<vk::Framebuffer>,
    /// One per swapchain image, because presentation may still be using an image's semaphore
    /// after the frame in flight that drew to it has moved on.
    render_finished: Vec<vk::Semaphore>,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipelines: Pipelines,
    /// The largest storage buffer, in bytes, that the device allows.
    max_storage_buffer_range: u64,
    command_pool: vk::CommandPool,
    frames: Vec<Frame>,
    frame_index: usize,
    needs_recreate: bool,
    debug: Option<DebugMessenger>,
    surface: vk::SurfaceKHR,
    surface_loader: khr::surface::Instance,
    swapchain_loader: khr::swapchain::Device,
    device: Device,
    instance: Instance,
    entry: Entry,
    window: Arc<Window>,
}

impl Renderer {
    /// Creates a renderer that draws into `window`, clearing it to `clear_color` (linear RGB) before
    /// each frame.
    ///
    /// This loads the Vulkan library at run time, creates an instance and a surface for the window,
    /// picks a device, and builds the swapchain and pipeline. It fails with a message, rather than
    /// panicking, when there is no Vulkan library or no suitable device. If it fails part way, the
    /// objects created so far are not freed, because the caller is expected to exit.
    pub fn new(window: Arc<Window>, clear_color: [f32; 3]) -> Result<Self, Box<dyn Error>> {
        let display = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();

        // SAFETY: loads the system Vulkan loader. The returned entry is kept for the renderer's
        // whole life, so the function pointers it hands out stay valid.
        let entry = unsafe { Entry::load() }
            .map_err(|e| format!("could not load the Vulkan library: {e}"))?;

        let (instance, validation) = create_instance(&entry, display)?;
        let debug = create_debug_messenger(&entry, &instance, validation)?;

        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        // SAFETY: the display and window handles come from `window`, which the renderer keeps
        // alive, and the surface is destroyed in `Drop` before the window.
        let surface =
            unsafe { ash_window::create_surface(&entry, &instance, display, window_handle, None) }
                .map_err(|e| format!("could not create a Vulkan surface: {e:?}"))?;

        let choice = select_device(&instance, &surface_loader, surface)?;
        let (device, graphics_queue, present_queue) = create_device(&instance, &choice)?;
        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);

        // SAFETY: `choice.physical` was enumerated from this instance.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(choice.physical) };
        // SAFETY: `choice.physical` was enumerated from this instance.
        let limits = unsafe { instance.get_physical_device_properties(choice.physical) }.limits;
        let samples = choose_samples(limits.framebuffer_color_sample_counts);
        let max_storage_buffer_range = u64::from(limits.max_storage_buffer_range);

        let surface_formats = unsafe {
            // SAFETY: the physical device and surface belong to this instance.
            surface_loader.get_physical_device_surface_formats(choice.physical, surface)
        }
        .map_err(|e| format!("could not query the surface formats: {e:?}"))?;
        let surface_format =
            choose_surface_format(&surface_formats).ok_or("the surface reports no formats")?;

        let render_pass = create_render_pass(&device, surface_format.format, samples)?;
        let descriptor_set_layout = create_descriptor_set_layout(&device)?;
        let pipeline_layout = create_pipeline_layout(&device, descriptor_set_layout)?;
        let pipelines = create_pipelines(&device, pipeline_layout, render_pass, samples)?;

        let command_pool = {
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(choice.graphics_family);
            // SAFETY: the device is valid and the family index is one it was created with.
            unsafe { device.create_command_pool(&info, None) }
                .map_err(|e| format!("could not create a command pool: {e:?}"))?
        };
        let descriptor_pool = create_descriptor_pool(&device)?;
        let descriptor_sets =
            allocate_descriptor_sets(&device, descriptor_pool, descriptor_set_layout)?;
        let frames = create_frames(&device, command_pool, &descriptor_sets)?;

        let mut renderer = Self {
            physical: choice.physical,
            memory_properties,
            graphics_family: choice.graphics_family,
            present_family: choice.present_family,
            graphics_queue,
            present_queue,
            surface_format,
            samples,
            clear_color,
            swapchain: vk::SwapchainKHR::null(),
            extent: vk::Extent2D::default(),
            views: Vec::new(),
            color: None,
            framebuffers: Vec::new(),
            render_finished: Vec::new(),
            render_pass,
            descriptor_set_layout,
            descriptor_pool,
            pipeline_layout,
            pipelines,
            command_pool,
            max_storage_buffer_range,
            frames,
            frame_index: 0,
            needs_recreate: true,
            debug,
            surface,
            surface_loader,
            swapchain_loader,
            device,
            instance,
            entry,
            window,
        };
        renderer.recreate_swapchain()?;
        Ok(renderer)
    }

    /// Marks the swapchain for recreation, because the window size or scale has changed.
    ///
    /// The swapchain is rebuilt by the next call to [`Renderer::draw`].
    pub fn resize(&mut self) {
        self.needs_recreate = true;
    }

    /// Draws one frame: the trails, dots and arrows of the bodies whose data is `data`, with the
    /// frame's `params`.
    ///
    /// `data` must be the storage buffer that the shader crate describes for `params`, which is
    /// checked. Nothing is drawn while the window has no area. Otherwise this waits for the frame
    /// in flight to finish, uploads the data, draws it into a swapchain image, and presents it.
    /// The swapchain is rebuilt when it is out of date or suboptimal.
    pub fn draw(&mut self, params: &Params, data: &[f32]) -> Result<(), Box<dyn Error>> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let expected = data_floats(params.body_count, params.sample_count)
            .ok_or("the body data is too large for the parameters")?;
        if data.len() != expected {
            return Err(format!(
                "the body data has {} numbers, but the parameters need {expected}",
                data.len()
            )
            .into());
        }
        let counts = draw_counts(params.body_count, params.sample_count)?;
        if self.needs_recreate && !self.recreate_swapchain()? {
            return Ok(());
        }

        let frame_index = self.frame_index;
        let in_flight = self.frames[frame_index].in_flight;
        let image_available = self.frames[frame_index].image_available;
        let command_buffer = self.frames[frame_index].command_buffer;
        let descriptor_set = self.frames[frame_index].descriptor_set;

        // SAFETY: the fence belongs to this device. Waiting for it makes the frame's previous
        // commands and body buffer free for reuse.
        unsafe { self.device.wait_for_fences(&[in_flight], true, u64::MAX) }
            .map_err(|e| format!("waiting for a frame failed: {e:?}"))?;

        self.upload_body_data(frame_index, data)?;

        // SAFETY: the swapchain and semaphore belong to this device.
        let acquired = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquired {
            Ok((index, suboptimal)) => {
                if suboptimal {
                    self.needs_recreate = true;
                }
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_recreate = true;
                return Ok(());
            }
            Err(e) => return Err(format!("acquiring a swapchain image failed: {e:?}").into()),
        };
        let image = image_index as usize;
        let render_finished = self.render_finished[image];

        // The fence is reset only now, when the submit below is certain to signal it again.
        // SAFETY: the fence belongs to this device and is not in use, because it was waited on.
        unsafe { self.device.reset_fences(&[in_flight]) }
            .map_err(|e| format!("resetting a fence failed: {e:?}"))?;

        self.record(command_buffer, image, descriptor_set, params, counts)?;

        let wait_semaphores = [image_available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let command_buffers = [command_buffer];
        let signal_semaphores = [render_finished];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);
        // SAFETY: the queue, command buffer, semaphores and fence all belong to this device, and
        // the command buffer was recorded above.
        unsafe {
            self.device
                .queue_submit(self.graphics_queue, &[submit], in_flight)
        }
        .map_err(|e| format!("submitting a frame failed: {e:?}"))?;

        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        // SAFETY: the present queue and swapchain belong to this device, and the semaphore is
        // signalled by the submit above.
        match unsafe {
            self.swapchain_loader
                .queue_present(self.present_queue, &present)
        } {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.needs_recreate = true,
            Err(e) => return Err(format!("presenting a frame failed: {e:?}").into()),
        }

        self.frame_index = (frame_index + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(())
    }

    /// Copies `data` into the frame's body buffer, growing the buffer when it is too small, and
    /// points the frame's descriptor set at the buffer. The frame's fence must have been waited on.
    ///
    /// # Errors
    ///
    /// Fails when `data` is larger than the storage buffer limit of the device.
    fn upload_body_data(&mut self, frame_index: usize, data: &[f32]) -> Result<(), Box<dyn Error>> {
        let bytes =
            u64::try_from(std::mem::size_of_val(data)).map_err(|_| "the body data is too large")?;
        if bytes > self.max_storage_buffer_range {
            return Err(format!(
                "the bodies need {bytes} bytes of storage, more than the device allows ({} bytes); \
                 use fewer bodies or samples",
                self.max_storage_buffer_range
            )
            .into());
        }
        let descriptor_set = self.frames[frame_index].descriptor_set;
        let buffer = match self.frames[frame_index].bodies.take() {
            Some(existing) if existing.capacity >= bytes => existing,
            old => {
                let current = old.as_ref().map_or(0, |b| b.capacity);
                let capacity = grown_capacity(bytes, current, self.max_storage_buffer_range);
                if let Some(old) = old {
                    old.destroy(&self.device);
                }
                let buffer = self.create_body_buffer(capacity)?;
                self.point_descriptor_at(descriptor_set, buffer.buffer);
                buffer
            }
        };
        // SAFETY: `buffer.mapped` points to `capacity >= bytes` bytes of host-visible memory that
        // only this frame uses, and its fence has been waited on. `data` is a live slice of `f32`,
        // which is plain data, so reading its `bytes` bytes is valid.
        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                buffer.mapped.cast::<u8>(),
                bytes as usize,
            );
        }
        self.frames[frame_index].bodies = Some(buffer);
        Ok(())
    }

    /// Points binding 0 of `set` at the whole of `buffer`. The set must not be in use by the GPU.
    fn point_descriptor_at(&self, set: vk::DescriptorSet, buffer: vk::Buffer) {
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info);
        // SAFETY: the set and the buffer belong to this device. The set's frame has been waited on,
        // so the GPU is not using the set, and `info` lives for the call.
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Creates a host-visible, coherent storage buffer of exactly `capacity` bytes, kept mapped.
    fn create_body_buffer(&self, capacity: u64) -> Result<BodyBuffer, Box<dyn Error>> {
        let info = vk::BufferCreateInfo::default()
            .size(capacity)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is valid and `info` is fully initialised.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| format!("could not create a storage buffer: {e:?}"))?;
        // SAFETY: `buffer` was just created on this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory_type = find_memory_type(
            &self.memory_properties,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or("no host-visible, coherent memory type for the body buffer")?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        // SAFETY: the allocation info names a memory type of this physical device.
        let memory = unsafe { self.device.allocate_memory(&allocation, None) }
            .map_err(|e| format!("could not allocate body memory: {e:?}"))?;
        // SAFETY: `memory` is at least as large as the buffer's requirements, and both were
        // created on this device.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("could not bind body memory: {e:?}"))?;
        // SAFETY: the whole allocation is host-visible, and it is not mapped yet.
        let mapped = unsafe {
            self.device
                .map_memory(memory, 0, requirements.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("could not map body memory: {e:?}"))?;
        Ok(BodyBuffer {
            buffer,
            memory,
            capacity,
            mapped,
        })
    }

    /// Records the commands that clear the swapchain image and draw the bodies.
    ///
    /// The descriptor set and the push constants are bound once. Then each kind of shape is drawn
    /// with its own pipeline, in the order trails, dots and arrows, and a kind with no vertices is
    /// skipped.
    fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        image: usize,
        descriptor_set: vk::DescriptorSet,
        params: &Params,
        counts: DrawCounts,
    ) -> Result<(), Box<dyn Error>> {
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.extent,
        };
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [
                    self.clear_color[0],
                    self.clear_color[1],
                    self.clear_color[2],
                    1.0,
                ],
            },
        }];
        let pass = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffers[image])
            .render_area(area)
            .clear_values(&clear_values);
        let viewports = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [area];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let shapes = [
            (self.pipelines.trails, counts.trails),
            (self.pipelines.dots, counts.dots),
            (self.pipelines.arrows, counts.arrows),
        ];

        // SAFETY: the command buffer belongs to this frame and its fence has been waited on, so it
        // is not executing. Every object used was created on this device, and the framebuffer,
        // descriptor set and pipelines were built for this swapchain and layout. `params` is
        // `repr(C)` with only 4-byte numbers and no padding, so its bytes are valid to read, and
        // the slice made from them lives for the call.
        unsafe {
            self.device
                .begin_command_buffer(command_buffer, &begin)
                .map_err(|e| format!("could not begin a command buffer: {e:?}"))?;
            self.device
                .cmd_begin_render_pass(command_buffer, &pass, vk::SubpassContents::INLINE);
            self.device.cmd_set_viewport(command_buffer, 0, &viewports);
            self.device.cmd_set_scissor(command_buffer, 0, &scissors);
            self.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
            let constants =
                std::slice::from_raw_parts(ptr::from_ref(params).cast::<u8>(), size_of::<Params>());
            self.device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                push_constant_stages(),
                0,
                constants,
            );
            for (pipeline, vertex_count) in shapes {
                if vertex_count > 0 {
                    self.device.cmd_bind_pipeline(
                        command_buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline,
                    );
                    self.device.cmd_draw(command_buffer, vertex_count, 1, 0, 0);
                }
            }
            self.device.cmd_end_render_pass(command_buffer);
            self.device
                .end_command_buffer(command_buffer)
                .map_err(|e| format!("could not end a command buffer: {e:?}"))?;
        }
        Ok(())
    }

    /// Rebuilds the swapchain and everything that depends on its size.
    ///
    /// Returns `false`, and leaves the swapchain marked for recreation, when the surface currently
    /// has no area.
    fn recreate_swapchain(&mut self) -> Result<bool, Box<dyn Error>> {
        // SAFETY: waits for all queued work on this device, so no frame still uses the old
        // swapchain or its resources.
        unsafe { self.device.device_wait_idle() }
            .map_err(|e| format!("waiting for the device failed: {e:?}"))?;

        // SAFETY: the physical device and surface belong to this instance.
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical, self.surface)
        }
        .map_err(|e| format!("could not query the surface capabilities: {e:?}"))?;
        let extent = self.choose_extent(&caps);
        if extent.width == 0 || extent.height == 0 {
            self.needs_recreate = true;
            return Ok(false);
        }

        self.destroy_swapchain_resources();
        let old = self.swapchain;

        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        let shared_families = [self.graphics_family, self.present_family];
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(self.surface_format.format)
            .image_color_space(self.surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .pre_transform(caps.current_transform)
            .composite_alpha(choose_composite_alpha(caps.supported_composite_alpha))
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(old);
        info = if self.graphics_family == self.present_family {
            info.image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        } else {
            info.image_sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&shared_families)
        };
        // SAFETY: `info` is fully initialised and refers to this surface and device. The old
        // swapchain is destroyed below, after this call has consumed it.
        let swapchain = unsafe { self.swapchain_loader.create_swapchain(&info, None) }
            .map_err(|e| format!("could not create the swapchain: {e:?}"))?;
        // SAFETY: the device is idle, so nothing uses the old swapchain. A null handle is valid.
        unsafe { self.swapchain_loader.destroy_swapchain(old, None) };
        self.swapchain = swapchain;
        self.extent = extent;

        // SAFETY: the swapchain was just created on this device.
        let images = unsafe { self.swapchain_loader.get_swapchain_images(swapchain) }
            .map_err(|e| format!("could not get the swapchain images: {e:?}"))?;

        let mut views = Vec::with_capacity(images.len());
        for &image in &images {
            views.push(create_image_view(
                &self.device,
                image,
                self.surface_format.format,
            )?);
        }
        self.views = views;

        if self.multisampled() {
            self.color = Some(self.create_color_target()?);
        }

        let mut framebuffers = Vec::with_capacity(self.views.len());
        for &view in &self.views {
            let attachments: Vec<vk::ImageView> = match &self.color {
                Some(color) => vec![color.view, view],
                None => vec![view],
            };
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(self.render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            // SAFETY: the render pass and image views belong to this device and have matching
            // formats and sample counts, and the size is the swapchain's.
            let framebuffer = unsafe { self.device.create_framebuffer(&info, None) }
                .map_err(|e| format!("could not create a framebuffer: {e:?}"))?;
            framebuffers.push(framebuffer);
        }
        self.framebuffers = framebuffers;

        let mut render_finished = Vec::with_capacity(images.len());
        for _ in &images {
            // SAFETY: a default create info is valid, and the device is valid.
            let semaphore = unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .map_err(|e| format!("could not create a semaphore: {e:?}"))?;
            render_finished.push(semaphore);
        }
        self.render_finished = render_finished;

        self.needs_recreate = false;
        Ok(true)
    }

    /// Frees the views, framebuffers, colour target and semaphores that depend on the swapchain.
    ///
    /// The device must be idle.
    fn destroy_swapchain_resources(&mut self) {
        // SAFETY: the device is idle (the callers wait for it first), so none of these objects is
        // in use. Each handle is destroyed once, then cleared from the renderer.
        unsafe {
            for framebuffer in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(framebuffer, None);
            }
            if let Some(color) = self.color.take() {
                self.device.destroy_image_view(color.view, None);
                self.device.destroy_image(color.image, None);
                self.device.free_memory(color.memory, None);
            }
            for view in self.views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            for semaphore in self.render_finished.drain(..) {
                self.device.destroy_semaphore(semaphore, None);
            }
        }
    }

    /// Creates the multisampled colour image that is resolved into the swapchain images.
    fn create_color_target(&self) -> Result<ColorTarget, Box<dyn Error>> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(self.surface_format.format)
            .extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(self.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the device is valid and `info` is fully initialised.
        let image = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("could not create the colour image: {e:?}"))?;
        // SAFETY: `image` was just created on this device.
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let memory_type = find_memory_type(
            &self.memory_properties,
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or("no device-local memory type for the colour image")?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        // SAFETY: the allocation names a memory type of this physical device.
        let memory = unsafe { self.device.allocate_memory(&allocation, None) }
            .map_err(|e| format!("could not allocate colour memory: {e:?}"))?;
        // SAFETY: the memory satisfies the image's requirements and both belong to this device.
        unsafe { self.device.bind_image_memory(image, memory, 0) }
            .map_err(|e| format!("could not bind colour memory: {e:?}"))?;
        let view = create_image_view(&self.device, image, self.surface_format.format)?;
        Ok(ColorTarget {
            image,
            memory,
            view,
        })
    }

    /// Chooses the swapchain size. The surface's size is used when it reports one, and otherwise
    /// the window's size, clamped to the surface's limits.
    fn choose_extent(&self, caps: &vk::SurfaceCapabilitiesKHR) -> vk::Extent2D {
        if caps.current_extent.width != u32::MAX {
            return caps.current_extent;
        }
        let PhysicalSize { width, height } = self.window.inner_size();
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    }

    /// Whether the colour attachment is multisampled and so needs a resolve into the swapchain.
    fn multisampled(&self) -> bool {
        self.samples != vk::SampleCountFlags::TYPE_1
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // SAFETY: waiting for the device to go idle means nothing is still in use, so the objects
        // below can be destroyed in dependency order: frames, swapchain resources, pipelines,
        // pipeline layout, descriptor pool and layout, render pass, command pool, swapchain,
        // device, surface, debug messenger, instance. The surface is destroyed before the window,
        // which is the last field dropped.
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        for frame in self.frames.drain(..) {
            // SAFETY: the device is idle, so the frame's sync objects and buffer are not in use.
            unsafe {
                self.device.destroy_semaphore(frame.image_available, None);
                self.device.destroy_fence(frame.in_flight, None);
            }
            if let Some(buffer) = frame.bodies {
                buffer.destroy(&self.device);
            }
        }
        self.destroy_swapchain_resources();
        // SAFETY: each handle is destroyed once and only after everything that uses it.
        unsafe {
            self.device.destroy_pipeline(self.pipelines.trails, None);
            self.device.destroy_pipeline(self.pipelines.dots, None);
            self.device.destroy_pipeline(self.pipelines.arrows, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            if let Some(debug) = self.debug.take() {
                debug
                    .loader
                    .destroy_debug_utils_messenger(debug.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        // The entry owns the loaded Vulkan library, so it must outlive every call above. It is
        // dropped with the renderer after this point, which unloads the library.
        let _ = &self.entry;
    }
}

impl BodyBuffer {
    /// Unmaps and frees the buffer. The device must not be using it.
    fn destroy(self, device: &Device) {
        // SAFETY: the caller guarantees the device is not using the buffer, and the memory was
        // mapped by `create_vertex_buffer`, so unmapping it is valid once.
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Creates the Vulkan instance, with the surface extensions the window needs, portability
/// enumeration where it is advertised, and the validation layer in debug builds when installed.
///
/// Returns the instance and whether the validation layer was enabled.
fn create_instance(
    entry: &Entry,
    display: RawDisplayHandle,
) -> Result<(Instance, bool), Box<dyn Error>> {
    // SAFETY: queries the loader for instance extensions, with no extra state.
    let extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("could not list Vulkan instance extensions: {e:?}"))?;
    // SAFETY: queries the loader for instance layers, with no extra state.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(|e| format!("could not list Vulkan layers: {e:?}"))?;

    let mut extension_names: Vec<*const c_char> =
        ash_window::enumerate_required_extensions(display)
            .map_err(|e| format!("could not list the window's Vulkan extensions: {e:?}"))?
            .to_vec();
    let mut flags = vk::InstanceCreateFlags::empty();
    if has_extension(&extensions, PORTABILITY_ENUMERATION) {
        extension_names.push(PORTABILITY_ENUMERATION.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }

    let validation = validation_enabled(&layers, &extensions);
    let mut layer_names: Vec<*const c_char> = Vec::new();
    if validation {
        layer_names.push(VALIDATION_LAYER.as_ptr());
        extension_names.push(ext::debug_utils::NAME.as_ptr());
    }

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"gravity-viewer")
        .api_version(API_VERSION);
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layer_names)
        .enabled_extension_names(&extension_names)
        .flags(flags);
    // SAFETY: every name in `info` was checked against the loader's lists above, and the
    // pointers refer to static strings or to `CStr` constants that live for the whole call.
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| format!("could not create a Vulkan {API_VERSION_LABEL} instance: {e:?}"))?;
    Ok((instance, validation))
}

/// The version of [`API_VERSION`] in the words used in error messages.
const API_VERSION_LABEL: &str = "1.2";

/// Whether the validation layer and the debug utils extension are both available. Validation runs
/// only in debug builds.
fn validation_enabled(
    layers: &[vk::LayerProperties],
    extensions: &[vk::ExtensionProperties],
) -> bool {
    cfg!(debug_assertions)
        && layers
            .iter()
            .any(|l| c_name(&l.layer_name) == VALIDATION_LAYER)
        && has_extension(extensions, ext::debug_utils::NAME)
}

/// Creates a debug messenger that prints warnings and errors to stderr, if validation is enabled.
fn create_debug_messenger(
    entry: &Entry,
    instance: &Instance,
    validation: bool,
) -> Result<Option<DebugMessenger>, Box<dyn Error>> {
    if !validation {
        return Ok(None);
    }
    let loader = ext::debug_utils::Instance::new(entry, instance);
    let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback));
    // SAFETY: the loader was created from this instance, and `info` names a valid callback.
    let messenger = unsafe { loader.create_debug_utils_messenger(&info, None) }
        .map_err(|e| format!("could not create the debug messenger: {e:?}"))?;
    Ok(Some(DebugMessenger { loader, messenger }))
}

/// Prints a validation or driver message to stderr.
///
/// # Safety
///
/// The Vulkan loader calls this with a valid callback-data pointer for the duration of the call.
unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the loader passes a valid pointer to callback data, whose message is a
    // NUL-terminated string that outlives this call.
    let message = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    eprintln!("[vulkan {severity:?} {types:?}] {message}");
    vk::FALSE
}

/// Picks the best physical device that can draw to `surface`.
///
/// A device qualifies when it supports the Vulkan API version, the Vulkan memory model and the
/// tessellation shaders that the shader uses, has `VK_KHR_swapchain`, and has a graphics queue
/// and a queue that can present to the surface. Discrete GPUs are preferred to integrated ones,
/// and both to any other kind.
fn select_device(
    instance: &Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<DeviceChoice, Box<dyn Error>> {
    // SAFETY: enumerates the devices of this instance.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("could not enumerate Vulkan devices: {e:?}"))?;

    let mut best: Option<(u32, DeviceChoice)> = None;
    for physical in devices {
        // SAFETY: `physical` was enumerated from this instance.
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        if properties.api_version < API_VERSION || !supports_required_features(instance, physical) {
            continue;
        }
        // SAFETY: `physical` was enumerated from this instance.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|e| format!("could not list device extensions: {e:?}"))?;
        if !has_extension(&extensions, khr::swapchain::NAME) {
            continue;
        }
        let Some((graphics_family, present_family)) =
            find_queue_families(instance, surface_loader, physical, surface)?
        else {
            continue;
        };
        let rank = device_rank(properties.device_type);
        if best.as_ref().is_none_or(|(best_rank, _)| rank > *best_rank) {
            best = Some((
                rank,
                DeviceChoice {
                    physical,
                    graphics_family,
                    present_family,
                    portability: has_extension(&extensions, PORTABILITY_SUBSET),
                },
            ));
        }
    }

    best.map(|(_, choice)| choice).ok_or_else(|| {
        format!(
            "no Vulkan device can draw to this window: it needs Vulkan {API_VERSION_LABEL}, \
             the Vulkan memory model, tessellation shaders, a graphics queue, presentation to the \
             window and VK_KHR_swapchain"
        )
        .into()
    })
}

/// Whether the device supports the Vulkan memory model, which the shader module declares, and the
/// tessellation shaders, which its tessellation stages use.
fn supports_required_features(instance: &Instance, physical: vk::PhysicalDevice) -> bool {
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let tessellation_shader = {
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
        // SAFETY: `physical` was enumerated from this instance, and `features` has a valid pNext
        // chain holding the Vulkan 1.2 feature struct, which the call fills in.
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
        features.features.tessellation_shader == vk::TRUE
    };
    tessellation_shader && features12.vulkan_memory_model == vk::TRUE
}

/// Finds a graphics queue family and a family that can present to `surface`, preferring one
/// family that does both. Returns `None` when either is missing.
fn find_queue_families(
    instance: &Instance,
    surface_loader: &khr::surface::Instance,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> Result<Option<(u32, u32)>, Box<dyn Error>> {
    // SAFETY: `physical` was enumerated from this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let mut graphics = None;
    let mut present = None;
    for (index, family) in families.iter().enumerate() {
        let index = u32::try_from(index).map_err(|_| "too many queue families")?;
        // SAFETY: `physical` and `surface` belong to the same instance.
        let can_present =
            unsafe { surface_loader.get_physical_device_surface_support(physical, index, surface) }
                .map_err(|e| format!("could not query presentation support: {e:?}"))?;
        let can_draw = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        if can_draw && can_present {
            return Ok(Some((index, index)));
        }
        if can_draw && graphics.is_none() {
            graphics = Some(index);
        }
        if can_present && present.is_none() {
            present = Some(index);
        }
    }
    Ok(graphics.zip(present))
}

/// Creates the logical device and its graphics and present queues.
fn create_device(
    instance: &Instance,
    choice: &DeviceChoice,
) -> Result<(Device, vk::Queue, vk::Queue), Box<dyn Error>> {
    let mut families = vec![choice.graphics_family];
    if choice.present_family != choice.graphics_family {
        families.push(choice.present_family);
    }
    let priorities = [1.0_f32];
    let queue_infos: Vec<vk::DeviceQueueCreateInfo> = families
        .iter()
        .map(|&family| {
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)
        })
        .collect();
    let mut extension_names = vec![khr::swapchain::NAME.as_ptr()];
    if choice.portability {
        extension_names.push(PORTABILITY_SUBSET.as_ptr());
    }
    // The shader declares the Vulkan memory model, so the device must enable it, and the
    // tessellation stages need the tessellation feature.
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default().vulkan_memory_model(true);
    let features = vk::PhysicalDeviceFeatures::default().tessellation_shader(true);
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&extension_names)
        .enabled_features(&features)
        .push_next(&mut features12);
    // SAFETY: `choice.physical` is a device of this instance, the queue families were found on
    // it, and every extension named was checked to be advertised.
    let device = unsafe { instance.create_device(choice.physical, &info, None) }
        .map_err(|e| format!("could not create the Vulkan device: {e:?}"))?;
    // SAFETY: both families were requested with at least one queue each.
    let graphics = unsafe { device.get_device_queue(choice.graphics_family, 0) };
    // SAFETY: as above, for the present family.
    let present = unsafe { device.get_device_queue(choice.present_family, 0) };
    Ok((device, graphics, present))
}

/// Creates the render pass: one subpass that clears a colour attachment and, when multisampled,
/// resolves it into the single-sample swapchain attachment.
fn create_render_pass(
    device: &Device,
    format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<vk::RenderPass, Box<dyn Error>> {
    let multisampled = samples != vk::SampleCountFlags::TYPE_1;
    let mut attachments = Vec::with_capacity(2);
    let colour_final = if multisampled {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::PRESENT_SRC_KHR
    };
    attachments.push(
        vk::AttachmentDescription::default()
            .format(format)
            .samples(samples)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(if multisampled {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            })
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(colour_final),
    );
    if multisampled {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
        );
    }

    let colour_refs = [vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    }];
    let resolve_refs = [vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    }];
    let mut subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs);
    if multisampled {
        subpass = subpass.resolve_attachments(&resolve_refs);
    }

    // Wait for the previous image's presentation to release it before writing its colour.
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let subpasses = [subpass];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    // SAFETY: the description is fully initialised and refers only to data that lives for the
    // call.
    unsafe { device.create_render_pass(&info, None) }
        .map_err(|e| format!("could not create the render pass: {e:?}").into())
}

/// The shader stages that read the push constants: the vertex stage and both tessellation stages.
fn push_constant_stages() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::TESSELLATION_CONTROL
        | vk::ShaderStageFlags::TESSELLATION_EVALUATION
}

/// Creates the descriptor set layout: one storage buffer at binding 0, which the vertex stage
/// reads.
fn create_descriptor_set_layout(
    device: &Device,
) -> Result<vk::DescriptorSetLayout, Box<dyn Error>> {
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: the bindings live for the call, and the device is valid.
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|e| format!("could not create the descriptor set layout: {e:?}").into())
}

/// Creates a pipeline layout with the body buffer's descriptor set layout, and the push constants
/// that hold the frame's [`Params`].
fn create_pipeline_layout(
    device: &Device,
    set_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, Box<dyn Error>> {
    let set_layouts = [set_layout];
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(push_constant_stages())
        .offset(0)
        .size(size_of::<Params>() as u32)];
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&ranges);
    // SAFETY: the layout info refers to arrays that live for the call, and the set layout belongs
    // to this device.
    unsafe { device.create_pipeline_layout(&info, None) }
        .map_err(|e| format!("could not create the pipeline layout: {e:?}").into())
}

/// Creates a pool with one storage buffer descriptor for each frame in flight, which also limits
/// the number of sets that it allocates.
fn create_descriptor_pool(device: &Device) -> Result<vk::DescriptorPool, Box<dyn Error>> {
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32)];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&sizes);
    // SAFETY: the sizes live for the call, and the device is valid.
    unsafe { device.create_descriptor_pool(&info, None) }
        .map_err(|e| format!("could not create the descriptor pool: {e:?}").into())
}

/// Allocates one descriptor set for each frame in flight, all with `layout`.
fn allocate_descriptor_sets(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<Vec<vk::DescriptorSet>, Box<dyn Error>> {
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: the layouts live for the call, and the pool and layout belong to this device.
    unsafe { device.allocate_descriptor_sets(&info) }
        .map_err(|e| format!("could not allocate descriptor sets: {e:?}").into())
}

/// Creates the three graphics pipelines, which draw patches with no vertex input: the trails with
/// [`TRAIL_PATCH_POINTS`] control points per patch, and the dots and arrows with
/// [`BODY_PATCH_POINTS`]. They all come from one shader module, which is patched first so that its
/// tessellation levels are decorated `Patch`.
fn create_pipelines(
    device: &Device,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    samples: vk::SampleCountFlags,
) -> Result<Pipelines, Box<dyn Error>> {
    let code = ash::util::read_spv(&mut Cursor::new(SHADER_SPV))
        .map_err(|e| format!("the embedded shader is not valid SPIR-V: {e}"))?;
    let code = decorate_patch_levels(&code);
    let info = vk::ShaderModuleCreateInfo::default().code(&code);
    // SAFETY: `code` is a complete SPIR-V module, as read by `read_spv`, and patching it adds
    // only decorations.
    let module = unsafe { device.create_shader_module(&info, None) }
        .map_err(|e| format!("could not create the shader module: {e:?}"))?;
    let result = build_pipelines(device, module, layout, render_pass, samples);
    // SAFETY: the shader module is no longer needed once the pipelines have been created from it,
    // whether or not that worked.
    unsafe { device.destroy_shader_module(module, None) };
    result
}

/// Builds the three pipelines from the entry points of `module`. Any pipeline that was created is
/// destroyed when the creation fails.
fn build_pipelines(
    device: &Device,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    samples: vk::SampleCountFlags,
) -> Result<Pipelines, Box<dyn Error>> {
    let trail_stages = [
        shader_stage(module, vk::ShaderStageFlags::VERTEX, c"trail_vs"),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            c"trail_tcs",
        ),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            c"trail_tes",
        ),
        shader_stage(module, vk::ShaderStageFlags::FRAGMENT, c"main_fs"),
    ];
    let dot_stages = [
        shader_stage(module, vk::ShaderStageFlags::VERTEX, c"dot_vs"),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            c"dot_tcs",
        ),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            c"dot_tes",
        ),
        shader_stage(module, vk::ShaderStageFlags::FRAGMENT, c"main_fs"),
    ];
    let arrow_stages = [
        shader_stage(module, vk::ShaderStageFlags::VERTEX, c"arrow_vs"),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            c"arrow_tcs",
        ),
        shader_stage(
            module,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            c"arrow_tes",
        ),
        shader_stage(module, vk::ShaderStageFlags::FRAGMENT, c"main_fs"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::PATCH_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples)
        .sample_shading_enable(false);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let trail_tessellation =
        vk::PipelineTessellationStateCreateInfo::default().patch_control_points(TRAIL_PATCH_POINTS);
    let body_tessellation =
        vk::PipelineTessellationStateCreateInfo::default().patch_control_points(BODY_PATCH_POINTS);

    let base = vk::GraphicsPipelineCreateInfo::default()
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);
    let infos = [
        base.stages(&trail_stages)
            .tessellation_state(&trail_tessellation),
        base.stages(&dot_stages)
            .tessellation_state(&body_tessellation),
        base.stages(&arrow_stages)
            .tessellation_state(&body_tessellation),
    ];
    // SAFETY: every create info refers to arrays and states that live until this call returns,
    // and the layout, render pass and shader module all belong to this device.
    let result =
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &infos, None) };
    match result {
        Ok(pipelines) => Ok(Pipelines {
            trails: pipelines[0],
            dots: pipelines[1],
            arrows: pipelines[2],
        }),
        Err((created, e)) => {
            for pipeline in created {
                if pipeline != vk::Pipeline::null() {
                    // SAFETY: the pipeline was created on this device and nothing uses it yet.
                    unsafe { device.destroy_pipeline(pipeline, None) };
                }
            }
            Err(format!("could not create the pipelines: {e:?}").into())
        }
    }
}

/// A shader stage that runs the entry point `name` of `module`.
fn shader_stage<'a>(
    module: vk::ShaderModule,
    stage: vk::ShaderStageFlags,
    name: &'a CStr,
) -> vk::PipelineShaderStageCreateInfo<'a> {
    vk::PipelineShaderStageCreateInfo::default()
        .stage(stage)
        .module(module)
        .name(name)
}

/// Creates the per-frame sync objects and command buffers.
fn create_frames(
    device: &Device,
    pool: vk::CommandPool,
    descriptor_sets: &[vk::DescriptorSet],
) -> Result<Vec<Frame>, Box<dyn Error>> {
    let allocation = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
    // SAFETY: the pool belongs to this device and the allocation is well formed.
    let command_buffers = unsafe { device.allocate_command_buffers(&allocation) }
        .map_err(|e| format!("could not allocate command buffers: {e:?}"))?;

    let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    for (command_buffer, &descriptor_set) in command_buffers.into_iter().zip(descriptor_sets) {
        // SAFETY: default create infos are valid, and the device is valid.
        let image_available =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                .map_err(|e| format!("could not create a semaphore: {e:?}"))?;
        // The fence starts signalled, so the first frame does not wait for a frame that never ran.
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        // SAFETY: the fence info is valid and the device is valid.
        let in_flight = unsafe { device.create_fence(&fence_info, None) }
            .map_err(|e| format!("could not create a fence: {e:?}"))?;
        frames.push(Frame {
            image_available,
            in_flight,
            command_buffer,
            bodies: None,
            descriptor_set,
        });
    }
    Ok(frames)
}

/// Creates a 2D colour image view of `image` with the given format.
fn create_image_view(
    device: &Device,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView, Box<dyn Error>> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` belongs to this device and the view info matches its format.
    unsafe { device.create_image_view(&info, None) }
        .map_err(|e| format!("could not create an image view: {e:?}").into())
}

/// Chooses an sRGB surface format, so that the linear colours written by the shader are encoded
/// on output. Falls back to the first format the surface offers.
fn choose_surface_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    formats
        .iter()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
            ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| formats.first())
        .copied()
}

/// Chooses a composite alpha mode, preferring opaque. Falls back to the first mode the surface
/// supports, or opaque when it reports none.
fn choose_composite_alpha(supported: vk::CompositeAlphaFlagsKHR) -> vk::CompositeAlphaFlagsKHR {
    [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ]
    .into_iter()
    .find(|&mode| supported.contains(mode))
    .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE)
}

/// Chooses the multisample count: 4x when available, otherwise the highest the device supports.
fn choose_samples(counts: vk::SampleCountFlags) -> vk::SampleCountFlags {
    if counts.contains(PREFERRED_SAMPLES) {
        return PREFERRED_SAMPLES;
    }
    SAMPLE_COUNTS
        .into_iter()
        .find(|&count| counts.contains(count))
        .unwrap_or(vk::SampleCountFlags::TYPE_1)
}

/// Ranks device types for selection: discrete, then integrated, then anything else.
fn device_rank(kind: vk::PhysicalDeviceType) -> u32 {
    match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 3,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
        _ => 1,
    }
}

/// Returns the first memory type that is allowed by `type_bits` and has all of `required`.
fn find_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    properties.memory_types[..properties.memory_type_count as usize]
        .iter()
        .enumerate()
        .find(|(index, memory)| {
            type_bits & (1 << index) != 0 && memory.property_flags.contains(required)
        })
        .and_then(|(index, _)| u32::try_from(index).ok())
}

/// The capacity to allocate for a body buffer that must hold `needed` bytes, currently holding
/// `current` bytes. Buffers at least double, so repeated growth is cheap, but the capacity never
/// exceeds `limit`, which the device allows. `needed` must not exceed `limit`.
fn grown_capacity(needed: u64, current: u64, limit: u64) -> u64 {
    needed
        .max(current.saturating_mul(2))
        .max(MIN_BODY_BUFFER_BYTES)
        .checked_next_power_of_two()
        .unwrap_or(u64::MAX)
        .min(limit)
}

/// The number of `f32` values in the body data for `body_count` bodies and `sample_count` samples,
/// or `None` if that overflows. The ages come first, then each body's part.
fn data_floats(body_count: u32, sample_count: u32) -> Option<usize> {
    let samples = sample_count as usize;
    (body_count as usize)
        .checked_mul(body_floats(samples))?
        .checked_add(samples)
}

/// The number of vertices to draw the trails, dots and arrows of `body_count` bodies, each with
/// `sample_count` kept samples.
///
/// # Errors
///
/// Returns a message naming the kind of shape whose count does not fit in a `u32`.
fn draw_counts(body_count: u32, sample_count: u32) -> Result<DrawCounts, String> {
    let trails = TRAIL_PATCH_POINTS
        .checked_mul(sample_count)
        .and_then(|n| n.checked_mul(body_count))
        .ok_or("too many trail vertices to draw")?;
    let arrows = ARROW_PATCHES
        .checked_mul(body_count)
        .ok_or("too many arrow vertices to draw")?;
    Ok(DrawCounts {
        trails,
        dots: body_count,
        arrows,
    })
}

/// Whether `name` is in a list of Vulkan extension or layer properties.
fn has_extension(extensions: &[vk::ExtensionProperties], name: &CStr) -> bool {
    extensions.iter().any(|e| c_name(&e.extension_name) == name)
}

/// Reads the NUL-terminated name in a fixed-size Vulkan string array.
fn c_name(bytes: &[c_char]) -> &CStr {
    // SAFETY: the Vulkan specification defines these names as NUL-terminated strings that fit
    // within the array, so the pointer is to a valid C string.
    unsafe { CStr::from_ptr(bytes.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_prefer_four_when_supported() {
        let counts = vk::SampleCountFlags::TYPE_1
            | vk::SampleCountFlags::TYPE_2
            | vk::SampleCountFlags::TYPE_4
            | vk::SampleCountFlags::TYPE_8;
        assert_eq!(choose_samples(counts), vk::SampleCountFlags::TYPE_4);
    }

    #[test]
    fn samples_fall_back_to_the_highest_supported() {
        let counts = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_2;
        assert_eq!(choose_samples(counts), vk::SampleCountFlags::TYPE_2);
        assert_eq!(
            choose_samples(vk::SampleCountFlags::TYPE_1),
            vk::SampleCountFlags::TYPE_1
        );
    }

    #[test]
    fn discrete_devices_rank_above_integrated_above_others() {
        assert!(
            device_rank(vk::PhysicalDeviceType::DISCRETE_GPU)
                > device_rank(vk::PhysicalDeviceType::INTEGRATED_GPU)
        );
        assert!(
            device_rank(vk::PhysicalDeviceType::INTEGRATED_GPU)
                > device_rank(vk::PhysicalDeviceType::CPU)
        );
    }

    #[test]
    fn surface_format_prefers_srgb() {
        let formats = [
            vk::SurfaceFormatKHR {
                format: vk::Format::A2B10G10R10_UNORM_PACK32,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_SRGB,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        assert_eq!(
            choose_surface_format(&formats).map(|f| f.format),
            Some(vk::Format::B8G8R8A8_SRGB)
        );
        assert_eq!(choose_surface_format(&[]).map(|f| f.format), None);
    }

    #[test]
    fn body_buffer_grows_by_doubling_with_a_floor_and_a_limit() {
        assert_eq!(grown_capacity(10, 0, u64::MAX), MIN_BODY_BUFFER_BYTES);
        assert_eq!(grown_capacity(5000, 0, u64::MAX), 8192);
        assert_eq!(grown_capacity(5000, 4096, u64::MAX), 8192);
        assert_eq!(grown_capacity(9000, 4096, u64::MAX), 16384);
        // The device's limit caps the growth, but the capacity still holds what is needed.
        assert_eq!(grown_capacity(5000, 0, 6000), 6000);
    }

    #[test]
    fn data_floats_counts_the_ages_and_each_body() {
        assert_eq!(data_floats(2, 3), Some(3 + 2 * body_floats(3)));
        assert_eq!(data_floats(0, 3), Some(3));
        assert_eq!(data_floats(u32::MAX, u32::MAX), None);
    }

    #[test]
    fn draw_counts_are_patches_for_each_shape() {
        assert_eq!(
            draw_counts(2, 3),
            Ok(DrawCounts {
                trails: TRAIL_PATCH_POINTS * 3 * 2,
                dots: 2,
                arrows: ARROW_PATCHES * 2,
            })
        );
        assert_eq!(
            draw_counts(0, 3),
            Ok(DrawCounts {
                trails: 0,
                dots: 0,
                arrows: 0,
            })
        );
    }

    #[test]
    fn draw_counts_report_an_overflow_by_shape() {
        assert!(draw_counts(u32::MAX, 2).unwrap_err().contains("trail"));
        assert!(draw_counts(u32::MAX, 0).unwrap_err().contains("arrow"));
    }

    #[test]
    fn memory_type_must_be_allowed_and_have_the_required_flags() {
        let mut properties = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            ..Default::default()
        };
        properties.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        properties.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        assert_eq!(find_memory_type(&properties, 0b11, host), Some(1));
        assert_eq!(find_memory_type(&properties, 0b01, host), None);
        assert_eq!(
            find_memory_type(&properties, 0b11, vk::MemoryPropertyFlags::DEVICE_LOCAL),
            Some(0)
        );
    }
}
