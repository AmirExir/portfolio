# Engineering Stories in Song

A small, static creative-storytelling section in the existing portfolio.

## Files

- `engineering-songs.html`: the public song page, embedded Suno players, factual AELab context, fallback song links, and complete lyrics.
- `assets/css/engineering-songs.css`: responsive styles scoped to `.song-page`.
- `assets/css/song-player.css`: shared responsive styles for the embedded players and the AELab listening panel.
- `index.html#aelab-song`: a click-to-play player directly inside the AELab project section, reachable from the selected-work card.
- `index.html#engineering-songs`: a short introduction before the Personal section.

The page reuses the existing portfolio stylesheet, buttons, colors, and screen-reader utilities. It requires no JavaScript, new framework, build step, or account integration. The official `https://suno.com/embed/{clip-id}` players play within the page after the visitor presses Play. The AELab section shows Take 1; the song page shows Take 1 and offers Take 2 in a native disclosure. The fallback song links open Suno in a new tab. The website does not download or rehost the audio.

## Content

Episode 01 is **Make Room for the Engineer**, about AELab study workflow automation. The scope includes steady-state, stability, and short-circuit study automation plus model validation, as confirmed by Amir.

Take 1: https://suno.com/song/4f016b78-93ba-4ad5-b86b-50317e854ee1
Take 2: https://suno.com/song/0f30ef4c-cac7-452f-bebf-836a8fa6c7cc

The visible credit states that Suno generated the music/vocals and AI assisted the lyrics. The page includes no savings percentages, unrestricted study-coverage claims, confidential case data, recruiter conversations, or private interview-answer corpus.

For a new episode, use only the factual public project summary and the final lyrics. Check project links, unique IDs, and small-screen layout. Preserve access to the engineering project alongside the song.

## Publication and audio

The page presents the selected songs as a personal creative experiment. Song links can be shared under Suno's applicable terms. Rehosting downloaded audio or using it commercially requires the rights applicable to that output and a download obtained through Suno's approved channel. Check the current terms at https://suno.com/terms before adding audio files or promotional video.

The December 2026 Suno help pages describe commercial rights for songs downloaded while subscribed: https://help.suno.com/en/articles/9601665. Older help articles describe a different generation-time rule, so use the current terms and account entitlements.

## Validation

The authoring checks verify the new page's ID uniqueness, local fragment targets, song URLs, external-link attributes, stylesheet references, and the scoped homepage insertion. A separate content/accessibility review was completed; keyboard skip-link and selection colors were corrected to a computed contrast of 13.13:1. No engineering code or data is changed.

Run the repository's static checks when a checkout is available:

```sh
python3 -m unittest discover -s tests -p 'test_portfolio_site.py'
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open `index.html#aelab-song` and `engineering-songs.html`. Verify that the project-card song link reaches the player; Play/Pause works inside the iframe without leaving the portfolio; playback starts only after interaction; and Take 2, lyrics, and both fallback links remain available. Check the player at narrow and wide viewport sizes. The external player depends on Suno and the visitor’s network; offline static checks cannot establish remote playback.
