# watercam

Reads an analog water meter (digit drums + red-needle dials) from the snapshots
of an ESP32-CAM running ESPHome, shows it in a small web UI and publishes it to
Home Assistant via MQTT discovery.

![UI](docs/ui.png)

## How it reads the meter

1. **Snapshot** – every `interval` seconds (default 1 s) a JPEG is fetched from
   the ESPHome `esp32_camera_web_server` snapshot endpoint.
2. **Registration** – the frame is matched against a reference image of the
   meter (SIFT + similarity transform), so a bumped camera does not matter.
3. **Dials** – the known needle shape is turned around each dial's pivot to the
   angle that matches the red in the image best. The dials are combined fine → coarse
   so each one agrees with the next finer one. This gives the fraction of a m³
   to 0.1 litre.
4. **Glare** – a needle under an LED reflection disagrees with its neighbours;
   it is then left out and its digit is inferred from the coarser dial. Near a
   digit boundary that inference can be off by one, so neighbouring digits are
   candidates too and the one matching the current flow wins.
5. **Plausibility** – the value may not run backwards and not rise faster than
   `max_flow`. Single bad frames are dropped; if the dials keep agreeing on a
   different value for 30 frames the reader follows them. After a gap in which
   more than half a m³ may have passed, the change is counted forward. The
   published value never goes down: it is held until the meter catches up.
6. **Whole m³** – counted from the dial fraction wrapping 0.999 → 0.000,
   starting at `initial_value`. State survives restarts (`/data/<meter>.json`).
7. **Drum check** – while the meter runs, each drum's image is stored as a
   template for the digit it must be showing. Once templates exist, a mismatch
   between drums and tracked value raises the *Drum mismatch* problem sensor.

## Home Assistant

With the MQTT integration (discovery on) each meter appears as a device with:

| Entity | |
|---|---|
| Water | m³, `total_increasing` – usable in the Energy dashboard |
| Flow | L/min |
| Today | litres since midnight |
| Camera | connectivity (diagnostic) |
| Last reading | timestamp (diagnostic) |
| Readable frames | % of frames that gave a reading (diagnostic) |
| Drum mismatch | problem (diagnostic) |

Topics: `watercam/<meter>/state` (JSON, retained), `watercam/status`
(`online`/`offline`, last will).

## Web UI / API

* `/` – last image (analysed or raw), value, flow, today, last hour, dial and
  drum details, statistics, 24 h consumption chart, camera / MQTT status
* `/api/status` – everything as JSON
* `/api/<meter>/image.jpg`, `/api/<meter>/raw.jpg` – latest annotated / raw frame
* `/api/<meter>/history` – `[[unix_time, m³], …]`, one point per minute, 48 h
* `/healthz` – 200 while all cameras answer

## Running

```sh
cp config/watercam.toml /somewhere/config/    # adjust url, positions, initial_value
echo 'WATERCAM_MQTT_PASSWORD=…' > watercam.env
docker compose up -d --build
```

The config is TOML, see [`config/watercam.toml`](config/watercam.toml). Paths
inside it (the reference image) are relative to the config file.

### Commands

```sh
docker exec watercam python -m watercam once main --debug /data/debug.jpg  # one reading
docker compose stop watercam && docker compose run --rm watercam set main 473 && docker compose up -d watercam  # fix whole m³
python -m watercam setup main --rotate -30.5    # grab a new reference image (drums horizontal)
```

### Setting up a new meter

1. Mount the camera, focus, and light the meter with white light so the red
   needles are visible. Avoid reflections on the dials.
2. `python -m watercam setup <name> --rotate <deg>` stores a reference image,
   rotated so the drums are horizontal.
3. Enter drum positions and dial centres (pixels in the reference image; the
   pivot of the needle, within about 2 % of the radius),
   `initial_value` (whole m³ on the drums) and `max_flow` in the config.
   Optionally set `usual_flow` (m³/h, highest flow seen in practice): it limits how
   many whole m³ may have passed in a long gap before the drums decide.
4. Run `once --debug` and check the annotated image.

## Daily pictures

Set `WATERCAM_PICTURES=/pictures` and mount a directory there to keep one
original picture per day and meter as training data, with the reading in
`<meter>/labels.csv`. It is the first frame of the day that is read without
doubt with the drums at rest, or from 22:00 on any frame. Up to 5 frames per
day that could not be read are kept in `<meter>/rejected/`.

## ESPHome

`esphome/watercam-house.yaml` is the camera firmware (AI-Thinker ESP32-CAM,
1024×768, WS2812B ring on GPIO12 as light). Keep only one client on the camera:
an open live stream slows snapshots down to seconds.

## archive/

`archive/watermeter.py` is the older reader for a Werner Schulz meter that was
filmed with an IR camera from 2019 to 2024 (digits only, decoded as a series).
