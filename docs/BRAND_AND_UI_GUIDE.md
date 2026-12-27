# AREWA AI Studio — Brand & UI Guide

## Identity
- Product: AREWA AI Studio
- Positioning: original from-scratch Hausa/English AI video research studio.
- Visual direction: modern AI, deep navy, electric blue, cyan and violet.
- Mark: geometric A, play triangle and orbit/film-strip motif.
- Primary colors: background #070F20, panel #101D38, blue #278CFF, cyan #35D8F4, violet #9850FF, text #EEF4FF.

## Assets
- `assets/brand/arewa-mark.svg`: scalable app mark and logo symbol.
- `assets/brand/favicon.svg`: browser icon.
- `web/studio.html`: responsive UI prototype with Dashboard, Text-to-Video, Image-to-Video, Video Editor, Projects and Settings.

## UI states and limitations
This is a frontend prototype. Prompt preparation, local image/video preview and navigation work in-browser. It does not generate video, persist projects, or connect to a model/GPU. Those functions require a trained model and backend API.

## Next engineering steps
1. Connect authenticated inference API when a trained checkpoint exists.
2. Add project persistence and safe upload limits.
3. Add real media processing and export pipeline.
4. Run accessibility, mobile viewport and browser tests.
5. Replace placeholder previews with actual model outputs after validation.
