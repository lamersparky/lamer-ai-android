# LAMER-AI 0.13 UI Style Alignment

This update uses the Plasma widget's blue illuminated control language as the reference for the desktop studio.

- Force Unload now has the same 42x40 control footprint and 30x30 icon size as Load/Eject.
- Desktop Pause/Resume/Stop controls use the widget's 84x54 button footprint.
- Plugin and tool path pickers use the shared 42x40 folder control.
- Plugin workflow actions use the bundled Apply, Next, Pause, Resume, Stop, and Save sprites instead of default Qt text buttons.
- Desktop Tools is now the same 30x30 circular plus control used by the widget.
- Desktop Voice uses a dark, cyan-outlined secondary-control treatment to match the widget's dark blue controls.
- Story Mode uses the same dark cyan-outlined treatment for its queue, transport, and Stop controls; the desktop QUEUE menu previews the ordered playlist.
- Plugin and profile action controls retain descriptive accessible names and tooltips.

Validation: all 26 Python regression scripts pass. A native CMake configure/build could not be completed in this environment because the Qt 6.7 development package is not installed.
