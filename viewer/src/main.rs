//! Shows the bodies of a gravity scene file in a window, drawn with Vulkan.
//!
//! Each redraw advances the simulation by the real time since the previous frame, scaled by the
//! scene's `time_scale`, with one fourth-order Runge-Kutta step. The bodies are drawn as dots of
//! the scene's `dot_diameter_mm`, each with a velocity arrow and a trail that fades behind it. The
//! viewport is the scene's `viewport` region when it has one, and otherwise is fitted to where the
//! bodies start. Either way the view does not follow the bodies.
//!
//! The CPU sends only the bodies' state, in model coordinates, and the viewport's parameters. The
//! GPU converts them to pixels and builds the shapes, so the CPU does no geometry.

mod renderer;
mod scene;
mod trails;
mod viewport;

use std::error::Error;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use gravity::entity::Entity;
use gravity::integrator::rk4_step;
use gravity::message::report;
use gravity::scene_file::{self, PhysicsSettings, Scene, ViewerSettings};
use renderer::Renderer;
use trails::Trails;
use viewport::Viewport;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

/// The window title.
const WINDOW_TITLE: &str = "gravity";

/// Millimetres per inch.
const MM_PER_INCH: f64 = 25.4;

/// The pixels per inch of a 1x display, which winit uses as the base for its scale factor.
const BASE_DPI: f64 = 96.0;

/// The smallest value that `--dpi` accepts, in pixels per inch.
const MIN_DPI: f64 = 1.0;

/// The largest value that `--dpi` accepts, in pixels per inch.
const MAX_DPI: f64 = 100_000.0;

/// The command-line help text.
const USAGE: &str = "\
Usage: gravity-viewer [OPTIONS] [scene.toml]

Shows the bodies of a gravity scene file in a window, drawn with Vulkan.
Without a file, it reads scene.toml in the working directory.
Close the window or press Escape to exit.

Options:
  --dpi <number>  The physical pixels per inch of the display, from 1.0 to 100000.0. Dots are
                  drawn at the size the scene file gives in millimetres, so this makes them
                  exactly that size. Without it, 96 dpi times the window's scale factor is
                  assumed.
  -h, --help      Print this help and exit.
";

/// What the command line asks for.
#[derive(Debug, PartialEq)]
enum Command {
    /// Print the help text and exit.
    Help,
    /// Open the window with these options.
    Run(Options),
}

/// The options for opening the window.
#[derive(Debug, Default, PartialEq)]
struct Options {
    /// The physical pixels per inch of the display, if given.
    dpi: Option<f64>,
    /// The scene file to read, if given. It may be a name that is not valid UTF-8.
    scene: Option<PathBuf>,
}

/// Parses the arguments after the program name.
///
/// Returns a message describing the problem when an option is unknown, a value is missing, the
/// `--dpi` value is not a number from [`MIN_DPI`] to [`MAX_DPI`], or there is more than one scene
/// file. Option names are ASCII, so an argument that is not valid UTF-8 is a scene file, unless it
/// starts with `-`, which makes it an unknown option.
fn parse_args<I>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut options = Options::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let text = arg.to_str();
        let (name, inline_value): (Option<&str>, Option<String>) =
            match text.and_then(|text| text.split_once('=')) {
                Some((name, value)) => (Some(name), Some(value.to_string())),
                None => (text, None),
            };
        match name {
            Some("-h" | "--help") => return Ok(Command::Help),
            Some("--dpi") => {
                let value = match inline_value {
                    Some(value) => value,
                    None => args
                        .next()
                        .ok_or_else(|| "--dpi needs a value, such as --dpi 220".to_string())?
                        .to_string_lossy()
                        .into_owned(),
                };
                options.dpi = Some(parse_dpi(&value)?);
            }
            _ if arg.to_string_lossy().starts_with('-') => {
                return Err(format!("unknown option '{}'", arg.to_string_lossy()))
            }
            _ if options.scene.is_some() => {
                return Err(format!(
                    "only one scene file can be given, not also '{}'",
                    arg.to_string_lossy()
                ))
            }
            _ => options.scene = Some(PathBuf::from(arg)),
        }
    }
    Ok(Command::Run(options))
}

/// Parses a `--dpi` value, which must be a number from [`MIN_DPI`] to [`MAX_DPI`]. NaN and the
/// infinities are outside that range.
fn parse_dpi(text: &str) -> Result<f64, String> {
    let dpi: f64 = text
        .parse()
        .map_err(|_| format!("--dpi needs a number, not '{text}'"))?;
    if (MIN_DPI..=MAX_DPI).contains(&dpi) {
        Ok(dpi)
    } else {
        Err(format!(
            "--dpi must be a number from {MIN_DPI} to {MAX_DPI}, not '{text}'"
        ))
    }
}

/// The physical pixels per millimetre. With a `--dpi` value it is exact; otherwise it is 96 dpi
/// times the window's scale factor.
fn pixels_per_mm(scale_factor: f64, dpi: Option<f64>) -> f64 {
    match dpi {
        Some(dpi) => dpi / MM_PER_INCH,
        None => BASE_DPI * scale_factor / MM_PER_INCH,
    }
}

/// The window, the renderer and the simulation state.
struct App {
    /// The settings of the physics, from the scene file's `[physics]` table.
    physics: PhysicsSettings,
    /// The settings of the viewer, from the scene file's `[viewer]` table.
    settings: ViewerSettings,
    /// The bodies' starting state. Without a `viewport` setting, the viewport is fitted to it. The
    /// viewport never follows the bodies.
    initial: Vec<Entity>,
    /// The bodies as they are now.
    entities: Vec<Entity>,
    /// The recent positions of the bodies, for their trails.
    trails: Trails,
    /// The bodies' linear RGB colours, in the same order.
    colors: Vec<[f32; 3]>,
    dpi: Option<f64>,
    pixels_per_mm: f64,
    viewport: Option<Viewport>,
    /// When the previous frame was simulated. `None` after a hidden or zero-sized period, so that
    /// the hidden time is not simulated as one large step.
    last_frame: Option<Instant>,
    occluded: bool,
    /// The first error that stopped the viewer.
    error: Option<Box<dyn Error>>,
    // The renderer is declared before the window so that it is dropped first.
    renderer: Option<Renderer>,
    window: Option<Arc<Window>>,
}

impl App {
    fn new(scene: Scene, dpi: Option<f64>) -> Self {
        let (initial, colors) = scene
            .bodies
            .into_iter()
            .map(|body| (body.entity, scene::linear_rgb(body.color)))
            .unzip();
        Self {
            physics: scene.physics,
            trails: Trails::new(scene.viewer.trail_seconds),
            settings: scene.viewer,
            initial,
            entities: Vec::new(),
            colors,
            dpi,
            pixels_per_mm: pixels_per_mm(1.0, dpi),
            viewport: None,
            last_frame: None,
            occluded: false,
            error: None,
            renderer: None,
            window: None,
        }
    }

    /// Records `error` and asks the event loop to exit.
    fn fail(&mut self, event_loop: &ActiveEventLoop, error: Box<dyn Error>) {
        self.error = Some(error);
        event_loop.exit();
    }

    /// Sets the viewport to the scene's `viewport` region, or else fits it to the initial bodies,
    /// for the current window size, and tells the renderer that its swapchain must be rebuilt.
    fn refit(&mut self) {
        let Some(window) = &self.window else {
            return;
        };
        let size = window.inner_size();
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        self.viewport = Some(match &self.settings.viewport {
            Some(bounds) => Viewport::show(bounds, width, height),
            None => Viewport::fit(&self.initial, width, height),
        });
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.resize();
        }
    }

    /// Simulates the elapsed real time, then sends the frame's parameters and the bodies' data to
    /// the GPU, and asks for the next frame.
    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let size = window.inner_size();
        if self.occluded || size.width == 0 || size.height == 0 {
            // Hidden: nothing to draw, and the clock restarts when the window is visible again.
            // The redraw is requested by the event that makes the window visible.
            self.last_frame = None;
            return;
        }

        let now = Instant::now();
        let real_elapsed = self
            .last_frame
            .map(|previous| now.duration_since(previous).as_secs_f64());
        if let Some(dt) = simulated_seconds(
            real_elapsed,
            self.settings.time_scale,
            self.settings.max_frame_seconds,
        ) {
            rk4_step(
                &mut self.entities,
                dt,
                self.physics.gravity,
                self.physics.softening_length,
            );
            self.trails.advance(dt, &self.entities);
        }
        self.last_frame = Some(now);

        let (Some(renderer), Some(viewport)) = (self.renderer.as_mut(), self.viewport.as_ref())
        else {
            return;
        };
        let params = scene::params(
            viewport,
            &self.settings,
            self.pixels_per_mm,
            self.entities.len(),
            self.trails.samples().len(),
        );
        let data = scene::body_data(&self.entities, &self.colors, &self.trails);
        if let Err(error) = renderer.draw(&params, &data) {
            self.fail(event_loop, error);
            return;
        }
        window.request_redraw();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let [width, height] = self.settings.window_size;
        let attributes = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(width, height));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => return self.fail(event_loop, Box::new(error)),
        };
        self.pixels_per_mm = pixels_per_mm(window.scale_factor(), self.dpi);
        self.entities = self.initial.clone();
        self.trails.start(&self.entities);
        let clear_color = scene::linear_rgb(self.settings.background);
        match Renderer::new(Arc::clone(&window), clear_color) {
            Ok(renderer) => self.renderer = Some(renderer),
            Err(error) => return self.fail(event_loop, error),
        }
        self.window = Some(window);
        self.refit();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.teardown();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Escape),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::Resized(_) => {
                self.refit();
                self.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.pixels_per_mm = pixels_per_mm(scale_factor, self.dpi);
                self.refit();
                self.request_redraw();
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if occluded {
                    // Hidden windows may get no redraw to notice the pause, so restart the clock.
                    self.last_frame = None;
                } else {
                    self.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => self.redraw(event_loop),
            _ => {}
        }
    }
}

impl App {
    /// Drops the renderer and then the window. This runs while the event loop, and so its display
    /// connection, is still open, which the surface and the swapchain need.
    fn teardown(&mut self) {
        self.renderer = None;
        self.window = None;
    }

    /// Asks the window for a redraw, when there is one.
    fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

/// The simulated seconds to step for a frame that took `real_elapsed` real seconds.
///
/// Returns `None` for the first frame, which has no elapsed time, and for a gap longer than
/// `max_frame_seconds`, which is a pause. Otherwise the elapsed time is scaled by `time_scale`,
/// the simulated seconds per real second.
fn simulated_seconds(
    real_elapsed: Option<f64>,
    time_scale: f64,
    max_frame_seconds: f64,
) -> Option<f64> {
    real_elapsed
        .filter(|&elapsed| elapsed <= max_frame_seconds)
        .map(|elapsed| elapsed * time_scale)
}

fn main() -> ExitCode {
    let options = match parse_args(std::env::args_os().skip(1)) {
        Ok(Command::Help) => {
            let printed = write!(io::stdout(), "{USAGE}").and_then(|()| io::stdout().flush());
            return if printed.is_ok() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        Ok(Command::Run(options)) => options,
        Err(message) => {
            report("gravity-viewer", message);
            let _ = writeln!(
                io::stderr(),
                "Try 'gravity-viewer --help' for more information."
            );
            return ExitCode::from(2);
        }
    };

    let path = options
        .scene
        .unwrap_or_else(|| PathBuf::from(scene_file::DEFAULT_PATH));
    let scene = match scene_file::load(&path) {
        Ok(scene) => scene,
        Err(message) => {
            report("gravity-viewer", message);
            let _ = writeln!(
                io::stderr(),
                "Try 'gravity-viewer --help' for more information."
            );
            return ExitCode::FAILURE;
        }
    };

    let event_loop = match EventLoop::new() {
        Ok(event_loop) => event_loop,
        Err(error) => {
            report(
                "gravity-viewer",
                format_args!("could not start the event loop: {error}"),
            );
            return ExitCode::FAILURE;
        }
    };
    let mut app = App::new(scene, options.dpi);
    if let Err(error) = event_loop.run_app(&mut app) {
        report(
            "gravity-viewer",
            format_args!("the event loop failed: {error}"),
        );
        return ExitCode::FAILURE;
    }
    if let Some(error) = app.error.take() {
        report("gravity-viewer", error);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    /// The viewer settings for the tests: the values that the default scene file gives.
    fn settings() -> ViewerSettings {
        ViewerSettings {
            time_scale: 1_500.0,
            max_frame_seconds: 1.0,
            window_size: [1280.0, 720.0],
            background: [0x19, 0x19, 0x21],
            dot_diameter_mm: 4.0,
            arrow_seconds: 20_000.0,
            arrow_shaft_width_mm: 0.3,
            arrow_head_length_mm: 1.5,
            arrow_head_width_mm: 1.2,
            trail_seconds: 30_000.0,
            trail_width_mm: 0.5,
            viewport: None,
        }
    }

    /// The simulated seconds for a frame of `real_elapsed`, with the test settings.
    fn step(real_elapsed: Option<f64>) -> Option<f64> {
        let s = settings();
        simulated_seconds(real_elapsed, s.time_scale, s.max_frame_seconds)
    }

    #[test]
    fn no_arguments_runs_with_default_options() {
        assert_eq!(parse_args(args(&[])), Ok(Command::Run(Options::default())));
    }

    #[test]
    fn help_flags_ask_for_help() {
        assert_eq!(parse_args(args(&["--help"])), Ok(Command::Help));
        assert_eq!(parse_args(args(&["-h"])), Ok(Command::Help));
    }

    #[test]
    fn dpi_takes_a_separate_or_inline_value() {
        let expected = Ok(Command::Run(Options {
            dpi: Some(220.0),
            scene: None,
        }));
        assert_eq!(parse_args(args(&["--dpi", "220"])), expected);
        assert_eq!(parse_args(args(&["--dpi=220"])), expected);
    }

    #[test]
    fn dpi_must_be_a_number_from_1_to_100000() {
        assert!(parse_args(args(&["--dpi", "0"])).is_err());
        assert!(parse_args(args(&["--dpi", "0.5"])).is_err());
        assert!(parse_args(args(&["--dpi", "-96"])).is_err());
        assert!(parse_args(args(&["--dpi", "100000.5"])).is_err());
        assert!(parse_args(args(&["--dpi", "1e9"])).is_err());
        assert!(parse_args(args(&["--dpi", "abc"])).is_err());
        assert!(parse_args(args(&["--dpi", "NaN"])).is_err());
        assert!(parse_args(args(&["--dpi", "inf"])).is_err());
        for value in ["1", "1.0", "100000", "100000.0"] {
            assert!(parse_args(args(&["--dpi", value])).is_ok(), "{value}");
        }
    }

    #[test]
    fn dpi_error_names_the_range() {
        let message = parse_args(args(&["--dpi", "0"])).expect_err("out of range");
        assert!(message.contains("from 1 to 100000"), "{message}");
    }

    #[test]
    fn dpi_without_a_value_is_an_error() {
        assert!(parse_args(args(&["--dpi"])).is_err());
    }

    #[test]
    fn scene_file_is_a_positional_argument() {
        let expected = Ok(Command::Run(Options {
            dpi: Some(220.0),
            scene: Some(PathBuf::from("a=b.toml")),
        }));
        assert_eq!(parse_args(args(&["a=b.toml", "--dpi", "220"])), expected);
        assert_eq!(parse_args(args(&["--dpi=220", "a=b.toml"])), expected);
    }

    #[test]
    fn unknown_options_and_extra_files_are_errors() {
        assert!(parse_args(args(&["--bogus"])).is_err());
        assert!(parse_args(args(&["a.toml", "b.toml"])).is_err());
    }

    #[test]
    fn unknown_option_error_names_the_option() {
        let message = parse_args(args(&["--bogus"])).expect_err("unknown");
        assert_eq!(message, "unknown option '--bogus'");
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_scene_file_name_is_accepted() {
        use std::os::unix::ffi::OsStringExt;

        let name = OsString::from_vec(b"scene-\xff.toml".to_vec());
        let expected = Ok(Command::Run(Options {
            dpi: None,
            scene: Some(PathBuf::from(&name)),
        }));
        assert_eq!(parse_args([name]), expected);
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_options_are_errors_not_panics() {
        use std::os::unix::ffi::OsStringExt;

        let option = OsString::from_vec(b"-\xff".to_vec());
        assert!(parse_args([option]).is_err());

        let dpi_value = OsString::from_vec(b"\xff".to_vec());
        assert!(parse_args([OsString::from("--dpi"), dpi_value]).is_err());

        let extra = OsString::from_vec(b"\xfe.toml".to_vec());
        assert!(parse_args([OsString::from("a.toml"), extra]).is_err());
    }

    #[test]
    fn first_frame_takes_no_step() {
        assert_eq!(step(None), None);
    }

    #[test]
    fn normal_frame_is_scaled_by_time_scale() {
        let dt = step(Some(1.0 / 60.0)).expect("a step");
        assert!((dt - settings().time_scale / 60.0).abs() < 1e-9);
    }

    #[test]
    fn frame_of_exactly_the_limit_is_simulated() {
        assert_eq!(step(Some(1.0)), Some(settings().time_scale));
    }

    #[test]
    fn longer_gap_is_a_pause_with_no_step() {
        assert_eq!(step(Some(1.5)), None);
        assert_eq!(step(Some(120.0)), None);
    }

    #[test]
    fn simulated_seconds_uses_the_given_scale_and_limit() {
        assert_eq!(simulated_seconds(Some(0.5), 10.0, 1.0), Some(5.0));
        assert_eq!(simulated_seconds(Some(2.0), 10.0, 3.0), Some(20.0));
        assert_eq!(simulated_seconds(Some(2.0), 10.0, 1.0), None);
    }

    #[test]
    fn pixels_per_mm_uses_dpi_exactly_when_given() {
        assert_eq!(pixels_per_mm(2.0, Some(254.0)), 10.0);
    }

    #[test]
    fn pixels_per_mm_defaults_to_96_dpi_times_scale_factor() {
        let expected = 96.0 * 2.0 / 25.4;
        assert!((pixels_per_mm(2.0, None) - expected).abs() < 1e-12);
    }
}
