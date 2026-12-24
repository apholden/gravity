{ pkgs ? import <nixpkgs> {} }:

let
  # Libraries that the viewer opens at run time (Vulkan loader, Wayland and X11). Nothing links
  # against them, so they go on LD_LIBRARY_PATH rather than in buildInputs. Linux only.
  viewerLibraries = with pkgs; [
    vulkan-loader
    wayland
    libxkbcommon
    libx11
    libxcursor
    libxi
    libxrandr
  ];
in
pkgs.mkShell {
  buildInputs = with pkgs; [
    cargo
    rustc
    clippy
    rustfmt
    rust-analyzer
  ];

  shellHook = ''
    export RUST_SRC_PATH="${pkgs.rustPlatform.rustLibSrc}"
  '' + pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
    export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath viewerLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  '';
}
