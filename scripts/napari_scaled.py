"""
Start napari with a smaller UI, e.g. for small laptop screens.

Two independent knobs:
  --font-size  napari's own font size (default 7; napari's default is 9). Safe on any screen.
               Only applies to this session; saved napari settings are not changed.
  --scale      Qt scale factor for the whole UI (QT_SCALE_FACTOR; default 1.0 = off).
               Works well with Qt6 (napari >= 0.10). With Qt5 (older environments) it is
               unreliable: menus/text can be cut off, and if the screen's effective pixel
               ratio drops below 1 (e.g. a 100% screen with --scale 0.7) widgets are not
               drawn at all.

Usage:
    python napari_scaled.py                      # font size 7
    python napari_scaled.py --font-size 8
    python napari_scaled.py --scale 0.7          # shrink everything (Qt6)
    python napari_scaled.py --plugin             # also open the Grid Curator widget
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--font-size', type=int, default=7,
                        help="napari font size (napari default: 9). Default: 7")
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Qt scale factor (1.0 = off). See notes above. Default: 1.0')
    parser.add_argument('--plugin', action='store_true',
                        help='Open the Grid Curator widget on startup.')
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error('--scale must be > 0')
    if args.font_size <= 0:
        parser.error('--font-size must be > 0')

    # Both must be set before napari/Qt start. The env var overrides napari's
    # appearance.font_size for this process only (nothing is saved).
    os.environ['NAPARI_APPEARANCE_FONT_SIZE'] = str(args.font_size)
    if args.scale != 1.0:
        os.environ['QT_SCALE_FACTOR'] = str(args.scale)

    import napari
    from qtpy import QT_VERSION
    from qtpy.QtWidgets import QApplication

    viewer = napari.Viewer()

    if args.scale != 1.0 and QT_VERSION.startswith('5.'):
        ratio = QApplication.instance().primaryScreen().devicePixelRatio()
        print(f"WARNING: --scale with Qt5 (Qt {QT_VERSION}) is unreliable: menus/text may be cut off.")
        if ratio < 1:
            print(f"WARNING: --scale {args.scale} gives a device pixel ratio of {ratio:.2f} (< 1) on "
                  f"this screen, which Qt5 does not render (missing text/widgets). Use a larger "
                  f"--scale (>= {args.scale / ratio:.2f}), only --font-size, or a Qt6 environment.")

    if args.plugin:
        viewer.window.add_plugin_dock_widget('napari-grid-curator', 'Grid Curator')
    napari.run()


if __name__ == '__main__':
    main()
