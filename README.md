# Octave Filter

A JUCE audio plugin that provides:

- octave-width band-pass filtering
- one-third-octave band-pass filtering
- ISO centre-frequency snapping
- live response plotting
- constant-Q, Butterworth band, and phase-matched Linkwitz-Riley-style topologies
- selectable cascade depth from 12 dB/oct to 48 dB/oct
- wet/dry mix and output trim

## Build

This project defaults to the local JUCE checkout at `/Users/user/Documents/Fabric/JUCE`:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The plugin target is configured for `AU`, `VST3`, and `Standalone`.
