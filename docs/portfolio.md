# Portfolio website

The public portfolio is a static site served from the repository root. It presents Amir Exir’s engineering background, project demonstrations, credentials, and downloads. It requires no build step or JavaScript framework.

## File map

| Location | Purpose |
| --- | --- |
| `index.html` | Page content, project links, navigation, SEO metadata, and embedded media |
| `gnn-study.html` | Public case study comparing GNN predictions, physical approximations and AC reference results |
| `assets/css/portfolio.css` | Colors, typography, layouts, responsive rules, and print styles |
| `assets/css/portfolio-motion.css` | Bounded scene layouts, motion controls, and progressive visual enhancement |
| `assets/css/portfolio-cinematic.css` | Immersive hero, field-story composition, project windows, and large illustration chapters |
| `assets/css/project-stories.css` | Bounded project-story artwork, screenshot fallbacks, phase labels, and responsive stage controls |
| `assets/js/portfolio.js` | Navigation, selected-work search, galleries, email copying, and document feed rendering |
| `assets/js/engineering-scenes.js` | Deterministic canvas renderers for the grid, Atlas, retrieval, neural, forecast, and workflow illustrations |
| `assets/js/cinematic-fields.js` | Larger signal-field, evidence-flow, and learning illustrations |
| `assets/js/power-journey.js` | Single generation-to-load grid, paired sending/receiving substations and distribution feeders, and switching states |
| `assets/js/power-substation.js`, `assets/js/power-corridor.js` | Expanded receiving bay A and transmission right-of-way in the same grid canvas |
| `assets/js/grid-inspection.js` | Shared close-up lens, selection, and pointer, touch and keyboard controls for all eight scenes |
| `assets/js/image-inspection.js`, `assets/css/image-inspection.css` | Source-image magnifier for project galleries, the fault matrix and linked GNN screenshots |
| `assets/js/gnn-oneline.js`, `assets/js/gnn-study.js` | Local case, circuit and monthly recall readouts on the GNN study page |
| `assets/js/project-scene-kit.js` | Shared projection, geometry, line, glow, and label drawing helpers for project stories |
| `assets/js/fault-scene.js` | Synthetic signal, feature-extraction, and classification artwork |
| `assets/js/forecast-scene.js` | Illustrative demand landscape, forecast-origin plane, and future contours |
| `assets/js/portfolio-motion.js` | Shared animation scheduling, viewport visibility, pointer interaction, pause control, and canvas sizing |
| `assets/fonts/` | Self-hosted Instrument Serif font files and their license |
| `assets/images/grid-horizon-concept.jpg` | Labeled, AI-generated conceptual grid landscape in Field Notes |
| `assets/images/gnn-thermal-benchmark.webp` | Cropped browser capture of the Streamlit ACTIVSg2000 thermal benchmark, with the AC engine, held-out counts, recall and precision visible |
| `docs/visual-assets.md` | Artwork prompt, provenance, font source, and visual-content boundaries |
| `assets/favicon.svg` | Local browser icon |
| `grid-atlas.html`, `grid-atlas.js` | Existing standalone and embedded Grid Atlas |
| `ERCOTAPI/latest_ercot_updates.json` | Existing document snapshot consumed by the portfolio |
| Root images and PDFs | Existing public media and download addresses |
| `tests/test_portfolio_site.py` | Static local address and fragment validation |
| `tests/interview_shortcut.cjs` | Offline shortcut visibility, persistence, and blocked-storage checks |
| `tests/test_aelab_ui_download.py` | Existing AELab PDF download/checksum regression |
| `tests/test_aelab_gallery.py` | AELab slide preservation, screenshot integrity, and provenance regression |
| `tests/portfolio_browser.cjs` | Optional offline browser interaction checks |
| `tests/project_scene_states.cjs` | Dependency-free deterministic stage and boundary checks for the two project stories |
| `tests/power_journey_geometry.cjs` | Dependency-free equipment geometry, storage flow, fault-event gating, and canvas-state checks |

The Python applications, engineering datasets, Atlas data, and document ingestion pipelines retain their existing locations. Published image and PDF filenames also stay in place so external bookmarks and application references continue to work. New website-only media can go in `assets/images/` and new downloads in `assets/documents/`; update the corresponding links when adding them. Do not relocate engineering source data to website asset folders.

## Preview locally

From the repository root:

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/`. Use HTTP for previewing: opening `index.html` directly from disk can prevent the document feed and Atlas from fetching their local JSON files. Stop the server with Ctrl+C.

Deployment continues to use the static root and the existing `CNAME`, `robots.txt`, and `sitemap.xml`. No deployment settings or third-party application URLs were changed by the redesign. Update the home page’s `lastmod` in `sitemap.xml` when publishing a substantive content change.

## Personal InterviewBot shortcut

The interview assistant is no longer advertised in the public project cards.
After publishing this change, visit
`https://amirexirpe.com/#my-interview-bot` once in your own browser. An
**InterviewBot** link appears in the footer and stays available on later visits
to the ordinary portfolio URL in that browser. **Hide shortcut** removes the
preference. Repeat the setup on each device/browser you use; clearing site data
also clears the preference. If browser storage is unavailable, the shortcut
works for the current page visit only.

This is a visibility preference, not authentication. It does not identify the
owner, and the destination is discoverable in the public source. Access to the
hosted app must be restricted separately:

1. Open the interview app's settings in Streamlit Community Cloud.
2. Under **Sharing → Who can view this app**, choose **Only specific people can
   view this app**.
3. Keep only your own access. Remove any other invited viewers and review the
   GitHub collaborators who have developer access.
4. Verify that your signed-in browser can open the bot and a signed-out private
   browser window cannot read its stories or use its controls, even with the
   direct app URL.

Streamlit's [sharing documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
describes the hosting access control and the one-private-app limit. No custom
password, identity provider, or client-side access gate is added here. The
portfolio remains public; the unrelated **Ask Amir AI** assistant keeps its
existing public links. Local source changes cannot change or verify the hosted
Sharing setting.

App privacy does not protect files committed to a public GitHub repository or
served by its static site. The raw interview drafts stay in ignored local
storage, but committed answer JSON and old Git history remain readable. Keeping
the answer corpus private requires a private repository/storage deployment
separate from this public portfolio; changing `.txt` to `.json` is not access
control. See [InterviewBot's content notes](../interview_bot/README.md).

Run `node --test tests/interview_shortcut.cjs` to check the shortcut with a
minimal DOM harness. These offline tests do not verify browser rendering,
Streamlit sign-in, or hosted access permissions.

## Update content and addresses

The public project names are **Power Grid GNN**, **Power Fault Classifier**, and
**ERCOT Grid Intelligence Dashboard**. Use those names in the selected-work
cards, detailed project sections, and application titles. Load forecasting is
one capability of the ERCOT dashboard, not a second dashboard. The separate
**Hourly Load Forecast App** uses the historical AEP/PJM dataset and remains a
different project.

The Power Grid GNN card opens the [public results page](../gnn-study.html). Its
detail section links to the AEGLab desktop, a reproducible feeder dispatch, and local setup. The network and feeder-verification images are captures of the running application. The published results cover solver-verified research
on public cases. When updating headline counts, check test support, the alert
threshold and the comparison method against the [engineering evaluation](../GNN/RESULTS.md).
The three local GNN Streamlit launchers share one implementation. See the
[deployment mapping](app-deployments.md) for the existing app address and entry points.

On the GNN study page, hover over a bus to preview nominal kV and verified AC voltage in pu. Clicking or tapping a bus also sets the bus menu and AEGLab link. Point to a circuit for its source row, service state and continuous MVA rating. These values come from the same case as the bus menu and circuit table. Previewing a circuit never changes topology or runs a power flow.

Hover, tap or use the arrow keys on the monthly recall chart to highlight the voltage and thermal series together. Its readout shares the monthly table’s UTC month, accepted hours and formatted recall values. The table remains available for comparing months.

- Edit the six selected-work cards in `index.html` under `#projects`. Each card has `data-project-card` and a space-separated `data-category` using `engineering`, `ai`, or `data`. Search matches the text in these cards. Additional searchable terms can be supplied in `data-search`.
- Search and category filters apply to selected work. The complete project descriptions remain below and are linked through the “Go deeper” navigation. To feature another existing project, add a selected-work card linking to its section or heading ID.
- Maintain the selected card’s image link, title link, and text link together when changing its destination. Internal anchors must match an existing unique `id`.
- Keep paths relative to the repository root in HTML, and encode spaces as `%20`. CSS `url(...)` paths are relative to `assets/css/`; JavaScript feed paths resolve relative to the HTML document. The feed address is configured with `data-feed-url` on `#ercotUpdatesList`.
- Add gallery images inside `.carousel-track` using `.carousel-slide`. Include descriptive alt text. For technical galleries, `data-screenshot-gallery` uses that text to build a native image selector. The “Open image” link follows the active slide. Adjacent slides animate, and longer jumps skip the intervening images. Photo and certificate galleries use dots. All galleries support the arrow keys.
- Galleries advance every 5.2 seconds while at least a quarter of the gallery is visible in the active tab. Choosing a picture restarts the interval from that picture. Hovering or browsing with the keyboard temporarily holds playback. Pause keeps the current gallery manual until you select Play, even if you choose another picture. The site’s Pause animations control and system reduced-motion preference take priority.
- Hover over a screenshot to magnify its original pixels. Use **Magnify image** to keep the lens open and drag or use the arrow keys to pan. Escape, scrolling or changing slides closes it. Inspection holds autoplay and preserves a manual pause. Linked GNN screenshots open normally unless the magnifier is pinned. The same tool works on the fault confusion matrix.
- The AELAB project card and gallery open on the Dynamic Simulator run dashboard. The 40 slides include two built-in Help views, eight synthetic study views, 20 September application captures, original visualizations at positions 2, 4, 10, 23 and 25–28, and two portfolio screenshots at 29 and 30. `docs/aelab-gallery.json` and `tests/test_aelab_gallery.py` track order, source images and checksums. See `docs/visual-assets.md` for provenance and limitations.
- The AELAB section links to `aelab-guide.html` and the two blank Word report templates in `assets/aelab/`. Keep those links separate from the December overview PDF and PowerPoint. The online guide includes a light and dark comparison at `#dark-mode` and is also available from the hero downloads menu.
- The résumé/download disclosure and course certificate disclosure use native HTML `details` elements. They also work without JavaScript. Keep both AELab overview download links synchronized; advance their version query and the PDF checksum regression when replacing the document, while preserving its download filename.
- External links that open another tab use `rel="noopener noreferrer"`. Keep alternative contact methods available if the browser denies clipboard access.
- Maintain the three academic entries in `#education` separately from professional credentials. The section uses native fragment links and readable HTML, so the timeline does not depend on animation or JavaScript. Preserve the recorded institution names, degree types, study dates, and the AI degree's candidate status unless the owner provides updated information.

### Updating the AELab overview PDF

The December 19, 2026 edition contains 128 pages in the searchable PDF and 128 slides in the editable PowerPoint. Both use the 111 current desktop screenshots and twelve supplementary views from `psse_codes/Docs`. The 111 numbered screenshots show the highlighted tool in the navigation tree. The 104 tool-specific chat drafts and two supplementary chat examples also appear as searchable text. The examples use synthetic data. The PDF includes a linked workspace map and bookmarks. Pages 3 and 4 show F1 and offline manual search. Page 5 introduces dark mode. The Word report editors appear on pages 45 and 59. Page 47 shows the updated Fault Simulation form. Page 116 explains a 1,000 MW load comparison. The PDF links and the PowerPoint use the same version query, `overview-20261219-cover`.

For a replacement, build both files from the same release of `Docs/build_ui_overview.py` and `Docs/render_ui_overview.mjs`. Check the screenshots, report pages and links. Update the version query on all three links, the sizes and both hashes and page counts in `tests/test_aelab_ui_download.py` together.

**Archived October edition.** `docs/aelab-overview.json` and `scripts/build_aelab_overview.py` describe the earlier 73-page overview from `psse_codes` revision `a70134fc600d729ee5813502af2a26c26e86f7cf`. That edition had a cover, 17 feature pages and 55 archived screenshots. The script's default destination would overwrite the current download, even with previews enabled. Use a separate output for historical reproduction.

```sh
.venv/bin/python scripts/build_aelab_overview.py --source-root ../psse_codes --check-inputs
.venv/bin/python scripts/build_aelab_overview.py --source-root ../psse_codes --output /tmp/aelab-october.pdf --preview-dir /tmp/aelab-overview-review
```

The site combines self-hosted Instrument Serif with system fonts, existing project screenshots, and photography. The immersive hero introduces the engineering themes through an interactive signal field. The original `AmirinSubstation.jpeg` appears in the Field Notes section immediately below the opening material, with responsive WebP copies where supported. That original portrait remains visually separate from the labeled AI-generated grid landscape. Selected-work cards show actual project screenshots in application-window frames; detailed galleries retain their screenshots. Content and navigation remain available without JavaScript; galleries then scroll horizontally. The **Ask Amir AI** shortcut stays in the bottom-right corner as you scroll. On phones it displays a star and **AI**. The contact section also links to the assistant.

## Engineering motion

In **Power systems**, select **Overview**, **Substation** or **Right-of-way** above the artwork. Switching views preserves the operating state, event clock and motion preference. The overview runs left to right on desktop. On phones, generation sits above two parallel circuits, and distribution folds back toward the loads below.

Hover over equipment or a label to open a magnified view. Where space permits, gold brackets and a dashed guide connect the selected object to the lens. Drag horizontally on the object or lens to turn it, or click for a brief extra turn. Move away or press Escape to dismiss the lens within the current view. On a touchscreen, tap to inspect and tap the same object, the lens or empty space to dismiss. Vertical swipes still scroll the page.

**Substation** expands the receiving end of circuit A. The three gold rings mark one illustrative point of interconnection (POI) at the incoming A-frame. Its location is a drawing assumption. An actual POI depends on the applicable agreement. The [FERC interconnection explainer](https://www.ferc.gov/explainer-interconnection-notice-proposed-rulemaking) describes the terminology. The example makes no ownership or metering determination.

| Device | Illustrated connection | What to check with circuit A open |
| --- | --- | --- |
| CT, current transformer | Each phase passes through a separate primary bar before the HV breaker | Through-transfer stops |
| CCVT, coupling capacitor voltage transformer | Voltage tap on the incoming line | The line is isolated once both line terminals open |
| PT, inductive potential transformer | Voltage tap between the HV breaker and step-down transformer | The connected MV side can keep this side energized through B |

Select **Receiving A out** to see the opposite voltage states. The incoming line stays energized while the receiving HV and MV breakers isolate the transformer. Both voltage taps terminate at their respective instruments. The drawing omits secondary wiring and grounding and reports no measured current or voltage. See [Hitachi Energy’s instrument transformer overview](https://www.hitachienergy.com/in/en/products-and-solutions/instrument-transformers) and [GE Vernova’s CCV illustration, page 1](https://www.gevernova.com/grid-solutions/products/brochures/155921_169870_-grid-ais-l3-ccv_ansi-0028-202404.pdf#page=1) for equipment context.

**Right-of-way** shades the physical corridor shared by both circuits. The gold dashes show the assumed easement limits, which coincide with the corridor edges in this example. The hatched portion of the shed footprint illustrates a possible encroachment. The artwork supplies no parcel data, surveyed dimensions, clearance criteria or legal finding. See [Oncor’s discussion of transmission rights-of-way and easements](https://www.oncor.com/content/oncorwww/us/en/home/about-us/transmission-systems/vegetation-management-for-transmission.html) for the distinction between the corridor and the rights to use it.

Both details use the overview's drawing primitives and switching logic. Each has a separate cached layout so the equipment and labels fit at a useful scale. A detail shows only part of the system. The station view omits the remote fault location, and the corridor view omits the terminal breakers. Load the optional builders before `power-journey.js`. A missing builder hides its view button. With both builders absent the original overview remains available.

With keyboard focus on the grid, use the arrow keys to move between parts, Shift with Left or Right to change the viewing angle, and Enter for an extra turn. After a drag or angle adjustment the camera holds briefly, then eases back into its automatic sweep. With animations paused or reduced motion enabled, the camera holds the chosen angle until the next interaction.

The same controls work on both AI hero modes, the knowledge and learning chapters, the Atlas, retrieval and workflow illustrations, and the forecasting and fault stories. In a paused scene, click, tap or use the keyboard for a still close-up. The full interactive map keeps its own pan and zoom controls.

Each illustration registers projected regions in a stable order and redraws the selected detail from a second camera using the same geometry, time and stage. This keeps the overview and close-up synchronized during a drag. A scene is keyboard accessible only when a renderer has supplied selectable geometry. Changing modes, resizing or pausing clears the lens. A missing inspection script leaves the overview and project controls usable.

When the animation supplies a state, the second line of the caption shows the battery mode, breaker contact position, or energization of the inspected transmission span or receiving transformer. These captions describe only the illustration. An energized component can have no through-flow, including when a transformer is backfed. The selection brackets, dashed guide, and lens markings have no electrical meaning.

The close-up reprojects the selected part around its own vertical axis and uses the overview’s current contacts, flows and lights. The camera sweeps across the modeled faces because the cutaway geometry has open backs. The orbiting lights mark selection only. Inspection leaves the operating state and contingency clock unchanged. The original projected paths remain available for hit testing while the enlarged copy is drawn. Where conductors and structures overlap, the arrow keys provide access to individual parts.

The page uses eight scene types selected by `.motion-scene[data-scene]`: `field`, `atlas`, `evidence`, `rag`, `learning`, `forecast`, `fault`, and `workflow`. The large `field`, `evidence`, and `learning` scenes belong to `cinematic-fields.js`, which delegates the hero's power-systems mode to `power-journey.js`. Generation-to-load flow and contingency exploration are combined in this single hero grid. The former AELab grid canvas and its adapter were removed; AELab retains its actual application screenshots and study-capability content. The fault and forecast project renderers share the drawing helpers in `project-scene-kit.js`; the remaining compact technical insets use `engineering-scenes.js`. The controller reserves the `fault` and `forecast` types for their project renderers. It must not silently use the older compact forecast illustration if the new forecast module is unavailable. All geometry, motion, and traces are illustrative. They do not represent a study case, measured forecast performance, actual document retrieval, live grid telemetry, or an engineering conclusion.

The renderers draw projected 3D geometry with the browser's 2D canvas API. This keeps the site independent of WebGL, remote rendering libraries, model downloads, and a build pipeline. The tradeoff is that these are purpose-built illustrations rather than a general 3D viewer. Keep analysis tools and real datasets in their existing applications; never make the decorative renderers a source of engineering values.

The power journey illustrates six stages: generation and storage, step-up substations, transmission, step-down substations, distribution, and loads. Its opening equipment represents nuclear generation, gas generation, a hydroelectric dam, a wind farm, a solar farm, and battery storage. `[data-power-sources]` names these six technologies inside the stage legend. Battery storage represents energy storage and exchange, not a primary energy source. These are schematic equipment categories, not a proposed plant design, a particular utility's generation mix, or a physical site shared by every technology. The load destinations represent homes, data centers, crypto mining, industrial facilities, and commercial buildings, including two staggered high-rises. The high-rises use separate secondary service branches and the existing downstream-lighting behavior; their size does not imply a calculated demand or service-transformer rating. Desktop places the skyline behind the lower buildings, while mobile keeps it beside the load district. `[data-power-legend]` identifies the stages, and the power-mode description names the five load types. These labels appear only while the corresponding artwork is available and selected; AI modes use their own descriptions.

Each generation or storage source has its own three-phase tie line terminating at a dedicated bay on one of two sending-station busbars. Nuclear, hydro, and wind connect to sending station A; gas, solar, and battery storage connect to sending station B. This assignment is a schematic layout choice, not actual plant connectivity or dispatch data. There is no global generation collector or direct tie between the A/B sending busbars. Each station bus feeds its own step-up transformer and transmission circuit's sending breaker. Each circuit supplies a separate receiving step-down transformer with its own switchgear cabinet and MV outlet breaker. There are four main transformers: two sending and two receiving. Each receiving station then feeds its own three-phase distribution line, with three lower poles per line. The complete A/B supply paths connect to each other only at the load-side MV bus at the shared pad-mounted service transformer's primary terminals. Separate secondary service drops supply buildings and homes. The three phase conductors stay separate through the source ties, cabinets, and both pole lines; the service transformer has distinct primary and secondary terminals. Labels distinguish the paired substations, transmission circuits, and distribution feeders. Pole height, conductor placement, equipment dimensions, and service arrangements are illustrative rather than design specifications; the drawing does not assign voltage levels or model neutrals, grounding, or service protection.

Solar and battery equipment have separate DC pairs entering converters, with distinct AC terminals connecting to their dedicated source tie lines. Storage artwork cycles through discharge, idle, charge, and idle over 18.4 seconds. Discharge pulses move from DC storage through the converter and the battery's own AC tie toward sending station B; charging reverses the segment order and packet/trail direction along that same dedicated B tie into the converter and battery. Idle stops storage transfer without stopping the rest of the grid illustration. The cabinet's nonnumeric level indicator decreases during discharge and increases during charging. This is an animation convention, not a measured state of charge, capacity, charging schedule, efficiency, or dispatch result. Wind rotors and hydro spillway effects are likewise decorative motion rather than calculated generation.

The single grid uses a deterministic 26-second event sequence: normal flow, a localized lightning strike on circuit A, breaker opening, circuit isolation, resetting circuit A, and return to two-circuit operation. Each A/B supply path has its own source ties and sending bus, sending transformer, transmission circuit, receiving transformer, and distribution feeder. Both distribution feeders are normally connected to the load-side MV bus. Parallel operation assumes compatible voltage ratios, phase relationships, synchronization, and coordinated protection across both paths. When A's supply path is interrupted, through-transfer pulses stop on its source ties; the artwork does not calculate generator tripping, redispatch, or island operation. B's connected sources and network are assumed sufficient to maintain the shown load supply, including during the battery's charging and idle phases. No generation balance, capacity, voltage performance, stability, or N−1 adequacy is calculated. The load-side bus, service transformer, and secondary service drops remain common points. Redundancy of the illustrated upstream paths does not establish independence from all common-mode failures or continued supply after faults on these shared elements.

Each transmission circuit has three breaker poles at both terminals. A line fault opens both terminal breakers on circuit A while B's sending transformer, transmission circuit, receiving transformer, and distribution line retain a supply path to the loads. A's receiving-end breaker is also its receiving substation HV isolation point. The circuit-A outage leaves its MV breaker closed, so its receiving transformer and distribution feeder may remain energized by backfeed from B through the load-side MV bus even though they carry no illustrated through-flow. The separate “Receiving A out” state refers to the receiving substation: it opens that transformer's HV and MV breakers, isolating it on both sides. A's sending-end breaker remains closed and circuit A stays energized up to the open receiving HV terminal. A's distribution feeder can remain energized from its load-side connection up to the open MV breaker. B's complete supply path stays connected, with both its transmission and distribution flow emphasized during the outage. Station isolation is a static selected condition without a line lightning strike. These assumed switching arrangements describe the artwork; they are not operating instructions or a protection design.

Breaker opening, contact gaps, and operating-state annotations appear directly on the grid at the affected equipment. During opening or isolation, all three actual contacts and their terminal leads are highlighted. The highlight reuses the apparatus's projected geometry; it does not overlay a separately scaled switch symbol. Internal flow paths follow those same leads and closed contacts. Leaders connect state labels to the affected devices. The receiving-end breaker is also the receiving substation's HV isolation point. All three poles operate together, with contacts retracting along their conductors. Contact travel is schematic, not a scale equipment drawing or a validated mechanism. There is no separate breaker-detail panel or grid-control section below the animation. Flow emphasis on the healthy path explains redistribution qualitatively without reporting MW, current, loading, or a solved power-flow split. Contact reclosing resets playback and assumes the fault has cleared; it does not depict an automatic-reclosing scheme. The source-side battery remains upstream of the breakers. Continued supply comes through the alternate line and substation, not an implied downstream battery or UPS. The times are presentation timing, not relay delays or protection-study results. The strike is one short deterministic local pulse without full-canvas flashes or repeated strobing.

Contact continuity also determines the illustrated line state. Through-transfer stops as soon as either terminal separates. Until both terminals separate, the line remains connected to a source: the sending station or the healthy B path through A's connected receiving transformer and MV feeder. During reset, closing the sending end energizes the open-ended line; through-transfer resumes only after the receiving contact closes too. This distinguishes energization from transfer and prevents a separate timing threshold from dimming a line while both contacts still meet.

`PowerJourney.getEventState({time, state})` supplies the stage, contact positions, illustrative power/flash factors, and replay availability. Its `labels`, `eventCues`, and `cycleDuration` exports keep controller labels and renderer stages synchronized. `draw()` accepts separate ambient `time` and `eventTime` values, so replay does not reset generation/storage motion. `state` supports `auto`, `base`, `open`, `redistributed`, and `substation`. The two line-outage states retain an open circuit with different flow emphasis; `substation` isolates A's receiving transformer. There are no separate sending-station or distribution-feeder outage selections. `cinematic-fields.js` forwards the selected state. The native `[data-power-state-select]` menu in the existing hero footer updates the hero host's `data-scene-state` and repaints immediately. Its five options preserve the same state choices in one compact control; the selected option stays synchronized with replay. Manual states hold the event clock while ambient artwork may continue. Selecting Sequence resets event time without resuming a globally paused animation. `reducedMotion` freezes ambient artwork and removes lightning; `suppressFlash` removes only the bolt, preserving paused equipment orientation.

The native `[data-power-replay]` icon button sits beside the state menu and offers “Replay contingency” during motion through its accessible label and hover title. It is disabled while the automatic sequence is active. A manual selection remains replayable; replay returns the state selection to Auto. When paused or using reduced motion, the control instead toggles “Open circuit” and “Reset circuit,” displaying static isolated/restored states without resuming animation. The visible status beside the controls uses `aria-live="off"`. Only deliberate actions update `[data-power-announcement]`, including that loads remain supplied. The hero event clock advances only for power mode in Auto while its artwork host is visible. Visibility observation, resize, and bitmap sizing use that bounded host. AI modes and renderer fallbacks hide the compact `[data-power-controls]` group, including both the state menu and replay button. Mode crossfades suppress lightning, and a motion-preference change immediately repaints away an existing bolt even when the canvas is offscreen. An interrupted bolt stays suppressed until its strike phase ends, preventing repeated Pause/Play actions from revealing the same bright frame again. Engineering assumptions stay in this documentation; the hero retains concise stage labels.

Luminous trails pass through the projected vertices of the same routes in both directions. The alternate path brightens as it picks up supply. These pulses indicate conceptual energy flow. They do not depict electrons traveling from a generator to a load through an AC system, and no power flow, voltage, current, protection operation, or equipment rating is calculated. The step-down and distribution geometry communicates the electrical stages schematically, rather than specifying actual voltage levels or a utility's service topology. Keep these engineering limitations in the documentation; the on-page hero uses stage and destination labels without simulation or electron-motion warnings.

If `power-journey.js` fails to load or throws while drawing, the hero falls back to its original abstract grid field, hides the stage legend and grid controls, restores the general field description, and keeps the knowledge and learning modes available. A draw failure is logged once and disables further calls to the power renderer during the page session. Losing `project-scene-kit.js` only affects the fault and forecast project stories; it does not disable the hero grid.

The hero's native buttons switch between power systems, knowledge systems, and machine learning. With OffscreenCanvas, a 600 ms crossfade starts from the current blend, even on rapid changes. Other browsers show the mode with the largest weight. Pausing or enabling reduced motion settles the selected illustration immediately. Each AI mode links to its corresponding project. `[data-field-mode]` controls `#heroField`, with a single `aria-pressed` selection and a descriptive live region. Keyboard activation works through the buttons' native Enter/Space behavior. Selecting a mode redraws its illustration even when automatic motion is paused; it does not resume the animation. These controls stay hidden when their canvas cannot initialize or JavaScript is disabled.

The fault-detection and forecasting project stories use native `.scene-controls` buttons for “Sequence” (the `auto` state) and three manually selected stages. Both the scene host and its buttons use `data-scene-state`; scope button queries to `.scene-controls`. Each button targets its canvas host through `aria-controls`, and a single `aria-pressed` selection identifies the active choice. Selecting a manual stage repaints immediately, including while globally paused or under reduced motion, without restarting automatic motion. `[data-scene-phase]` describes the active visual stage with `aria-live="off"` so looping artwork does not repeatedly interrupt assistive technology. Controls appear only after a successful draw and disappear if that renderer fails. Story descriptions, project links, and screenshots remain available without JavaScript, canvas, or optional renderer assets.

These story stages explain methods rather than report results. The fault story uses synthetic traces to illustrate a signal window, feature extraction, and classification, without claiming a measured fault, classifier accuracy, or protection response time. The forecasting story separates a fixed historical demand landscape, forecast-origin plane, and alternative future contours. Its historical geometry does not change with animation time, and its future contours are neither a trained model's prediction nor a calibrated uncertainty interval. Animation duration is presentation timing, not engineering event time. Preserve these distinctions when updating the artwork or captions.

Each project renderer exposes `draw(ctx, options)`, `getStage({time, state})`, and a `labels` map. Fault and forecast use 12-second Auto cycles. Manual states hold their named stage while time may continue driving decorative pulses. Invalid state names use Auto, and negative or nonfinite times normalize to zero. Renderers do not create timers, modify the DOM, or resize canvases. Keep the phase resolver shared between its labels and drawing behavior so a selected label cannot drift from the displayed illustration.

`portfolio-motion.js` runs all renderers through one scheduler, capped at 30 frames per second. The hero renders first. Other scenes defer their first paint until they enter the viewport when IntersectionObserver is available. Rendering pauses when scenes leave the viewport or the document is hidden. The global “Pause animations” control stops automatic motion; “Play animations” resumes it. A system preference for reduced motion takes priority and displays static scenes. Scene content becomes visible after its first successful draw. Static scene styling, the original portrait, and project screenshots remain available if canvas initialization fails.

Scene hosts have bounded CSS heights and absolutely positioned canvases. `.hero-stage` and the enclosing `.hero` retain the 900px desktop / 980px mobile artwork bounds. The compact scenario menu and replay button fit inside the existing footer; the expertise strip immediately follows the hero, without an intervening control/detail section or additional height, including at 320px width. The hero's runtime height limit is 1000px, accommodating the 980px mobile composition for its generation/storage district; other cinematic scenes retain a 900px limit and compact insets a 360px limit. CSS dimensions determine the backing bitmap, never the reverse. The runtime also applies defensive canvas positioning and host bounds if component stylesheets are missing or stale. Pixel density is capped at 1.5x for cinematic scenes wider than 820px and 2x elsewhere, with each bitmap dimension limited to 2048 pixels. This limits rendering work and prevents the previous Retina resize feedback bug, where an enlarged canvas bitmap increased its parent size and triggered another enlargement. Preserve this separation whenever changing scene markup or styles.

To add a placement, reuse an existing scene type and the page's `.motion-scene` markup with its canvas and accessible surrounding text. Keep scene meaning in visible labels and project descriptions. The controller exposes interactive scenes as labeled groups and announces keyboard selections. Keep fallback artwork hidden from assistive technology. Use the shared animation loop and update asset version query strings together when publishing changes.

## Presentation refinements

- The dark, immersive opening contrasts with the lighter editorial and project sections. Large serif typography, the original field portrait, and real application screenshots give the animations context. Project URLs, downloads, and factual credentials remain tied to the existing portfolio; search inputs use 16px text to avoid mobile focus zoom.
- The two `work-card--featured` cards (AELab and Grid Atlas) lead the unfiltered collection above 1100px. Supporting cards follow in a four-column row. Filtering restores the regular grid; browsers without CSS `:has()` also retain the regular layout. Keep source order and `hidden` attributes intact.
- Experience uses a chronological rail, with the first listed role visually emphasized. Dates and roles are unchanged. The introductory column stays visible alongside the timeline on wide screens and returns to normal flow on smaller screens and in print.
- Navigation switches to its menu at 820px so intermediate tablet widths do not crowd the desktop links. Above 820px, bounded headline sizing and spacing keep the hero actions clear of the transmission labels without increasing the hero height. At 380px and below, the compact header hides its secondary tagline and the two hero actions use tighter padding while keeping 44px targets.
- Project cards respond to keyboard focus as well as pointer hover. Gallery arrows, pagination buttons and playback controls have 44px hit areas. Arrows share the image's grid row, so long pagination lists cannot move them over the page buttons. Galleries stay manual if visibility tracking or the motion controller is unavailable. Without JavaScript, images scroll horizontally.

## Validation

Run the local address checks without extra Python dependencies:

```sh
python3 -m unittest discover -s tests -p test_portfolio_site.py -v
python3 -m unittest discover -s tests -p test_aelab_gallery.py -v
node --check assets/js/portfolio.js
node --check assets/js/image-inspection.js
node --check assets/js/gnn-study.js
node --check assets/js/gnn-oneline.js
node --check assets/js/engineering-scenes.js
node --check assets/js/cinematic-fields.js
node --check assets/js/power-journey.js
node --check assets/js/power-substation.js
node --check assets/js/power-corridor.js
node --check assets/js/grid-inspection.js
node --check assets/js/project-scene-kit.js
node --check assets/js/fault-scene.js
node --check assets/js/forecast-scene.js
node --check assets/js/portfolio-motion.js
node tests/project_scene_states.cjs
node tests/power_journey_geometry.cjs
```

If pytest is available, include the existing download regression:

```sh
python3 -m pytest tests/test_portfolio_site.py tests/test_aelab_ui_download.py tests/test_aelab_gallery.py -q
```

The address checks cover the home page’s local links, images, scripts, stylesheet assets, embedded pages, and fragments, including case-sensitive filenames. They do not crawl remote applications or validate the entire repository.

Optional browser checks require Node.js and Playwright. They are development tools only; the deployed site has no package dependencies. Use an existing Playwright installation, or install one into a temporary directory:

```sh
npm install --prefix /tmp/portfolio-browser-check playwright
/tmp/portfolio-browser-check/node_modules/.bin/playwright install chromium
PORTFOLIO_PLAYWRIGHT_MODULE=/tmp/portfolio-browser-check/node_modules/playwright node tests/portfolio_browser.cjs
```

`PORTFOLIO_PLAYWRIGHT_MODULE` can point to another installed Playwright module. Set `PORTFOLIO_BROWSER_EXECUTABLE` to use an existing Chrome/Chromium executable instead of Playwright’s downloaded browser.

The portfolio suite checks rotation and restoration of every illustration while paused, drag input over a hidden fallback image, and screenshot magnification with touch and keyboard controls. For the separate GNN page, point `GNN_STUDY_PREVIEW` at a locally served copy of `gnn-study.html` and run `node tests/gnn_study_browser.cjs` with the same Playwright environment. It checks all 12 monthly readouts against the table, bus and circuit inspection, link behavior and missing-data fallbacks.

The geometry test samples the drawn paths of each selectable overview part at 320, 390, 640 and 1440 pixels. It also checks detail callouts, CT continuity, voltage tap placement, backfeed, the corridor strike and the shed overlap. The browser test exercises view changes during pause, label spacing, mouse hover, touch dismissal, keyboard navigation and restoration of the original still frame under reduced motion.

The browser test serves local files through intercepted requests and blocks external network requests. It checks all eight placed scene types and the absence of a second grid canvas, keyboard hero-mode and project-stage selection, distinct manual-stage frames, automatic animation and global pause/resume across all renderers, offscreen and document-visibility suspension, static reduced-motion rendering, and original portrait/project-image fallbacks. Manual project selection and Auto must not resume a globally paused scene. Project phase labels must match the selected stage, and controls must retain 44px targets on smaller screens. The browser checks also exercise each screenshot picker, including wrapping back to the first slide and updating the original image link. The separate Node state test covers hero transitions, pause and reduced motion. It locks each project's cycle boundaries, manual states, readable phase labels, default state, and invalid-input behavior without starting a browser or loading datasets. These are UI state tests, not engineering validation.

The power journey's six-stage order, six generation/storage labels, and five load labels are checked in grid mode, including unclipped captions on smaller viewports. AI modes must replace those annotations, and the hero must omit simulation and electron-motion warnings. The dependency-free power-journey test records actual canvas commands to verify repeatable geometry, finite drawing values, changing animated frames, pointer extremes, and balanced canvas state at desktop/mobile dimensions and after an injected drawing failure.

That test instruments private helpers only inside its VM copy; no test-only helpers are exposed by the deployed renderer. It verifies that the desktop, mobile, and narrow-phone layouts construct all six technologies with distinct shapes after removing translation, scale, color, and captions. It also checks separate AC terminals and DC pairs, storage-state boundaries, actual packet/trail reversal, AC/DC transfer ordering, and idle behavior. The ordering test observes pulses on the real model segments rather than repeating the renderer's schedule formula.

Event checks cover stage boundaries and replay lockout, actual contact gaps and reclose order, suppression of faulted-circuit transfer, and preserved healthy-circuit and downstream motion. The bolt must be deterministic and localized, with one bounded pulse per automatic cycle, no lightning under reduced motion, and no ambient reset when only flashes are suppressed. Browser checks cover replay cue selection, manual circuit and substation isolation through the native state menu and bounded hero/footer layout, static circuit opening/reset while paused or reduced, control visibility/fallbacks, retained flash suppression across repeated Pause/Play until the strike ends, and immediate flash removal when reduced motion is enabled with an already-painted strike offscreen. These tests cover illustrative geometry and animation logic, not engineering calculations. They complement visual inspection and do not certify equipment designs or validate a power-system model.

A context with `power-journey.js` blocked verifies the original field fallback and working AI controls. Another injects a draw failure after a successful power frame, verifying that the legend updates, fallback animation continues, AI modes remain distinct, and one warning reports the failure. A separate 2x context deliberately fails the motion component stylesheets and checks repeated resizes for bounded canvas and document dimensions. Another makes scene canvases return no 2D context, verifying that content, navigation, and filtering continue to work.

Additional contexts block the two project renderers or the fault/forecast drawing kit, verifying hidden unavailable controls, preserved story headings, screenshots and project links, and no substitution of the old compact forecast renderer. Blocking the drawing kit preserves the hero grid; blocking the power journey preserves AELab's screenshots. Conversely, blocking both older renderer families must leave both project stories and their controls functional, while the hero retains its static styling and copy. A late injected fault-renderer failure must restore its screenshot, hide only its controls, warn once, and leave neighboring project scenes and the hero working. The same content-preservation checks run without JavaScript and without canvas contexts.

Layout checks cover 320–1440 pixels, including both sides of the 480px/640px source-artwork breakpoints, a shorter 1440×800 desktop viewport, and both 1x and 2x pixel density. The visibility test dispatches a visibility-change event with simulated hidden state because operating-system background-tab behavior is unreliable in a headless browser.

Existing regression checks also cover the restored education timeline and native anchors, filtering/search/reset, keyboard and manual galleries, mobile navigation, clipboard failure, dated document snapshots, malformed feed responses, and unsafe document URLs. Education entries are checked for their source-backed dates, current candidate status, responsive bounds, and availability without JavaScript. Inspect representative desktop and mobile screenshots as well: functional checks cannot establish visual quality. Browser screenshots and temporary profiles should remain outside Git.

## Content boundaries

The engineering descriptions and credentials originate from the existing portfolio. Based on the owner-provided status, the AI master’s program is described as a graduating degree candidate rather than a conferred degree. Update that language after formal conferral. This design work does not independently validate professional credential status or introduce new engineering results.

The education timeline restores UT Austin (M.S. in Artificial Intelligence, August 2024–present), Lamar University (M.Eng. in Electrical and Computer Engineering, January 2019–May 2020), and Shahid Beheshti University (B.S. in Electrical and Computer Engineering, October 2012–July 2017). Institution names and study periods come from the repository résumé and earlier portfolio content. Conflicting GPA values in those sources are not displayed.

The ERCOT panel shows the snapshot’s generation date and supplied document status/effectiveness notes. A successful fetch does not prove that a document is current or governing. The panel reports missing metadata and load failures instead of presenting a saved feed as live regulatory information. The underlying feed, Atlas datasets, and engineering calculations are unchanged.

Remote Streamlit apps, credential badges, analytics, the music embed, and Atlas map dependencies still depend on their providers and network availability. Offline browser checks validate the portfolio interactions, not those external services.
