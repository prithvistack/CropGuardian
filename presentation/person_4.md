# Person 4: The body (server, sensors and pump, dashboard)

| | Person 1 | Person 2 | Person 3 | Person 4 |
|---|---|---|---|---|
| **Part** | The eyes | The evidence | The brain | **The body** |
| **Question answered** | What disease is it? | Why, how bad, and is it stress? | Is spraying worth it? | **How does it run and act?** |

Speaking time: about 4 minutes. You speak last, so you also run the demo and close.

## 1. The simple version

Eyes and a brain are no use without a body. My part connects everything: the sensors that feel the weather, the pump and fan that act, and the screen the farmer uses.

You upload a photo and, usually within a second or two, the dashboard shows the disease, the proof, the decision and the reason.

## 2. What to say

1. **The whole journey (45 seconds).** "A photo goes from the dashboard to our server. The server runs the models, reads the sensors, makes the decision, sends a command to the pump and returns the result."
2. **Sensors and pump (1 minute).** "An Arduino UNO Q reads temperature, humidity, soil moisture and gas every two seconds. It also switches the pump and fan."
3. **Built to fail safely (45 seconds).** "If the board disconnects, the system keeps running but makes no spray decision. After a spray it waits 10 to 15 seconds, so it can't spray again by accident."
4. **After harvest (30 seconds).** "The same sensors can watch stored tomatoes. If the air gets too warm, too humid or too gassy, the fan switches on."
5. **Testing (30 seconds).** "We have 242 automated tests, so a change in one part can't quietly break another."
6. **Close.** "CropGuardian names the disease, shows its evidence, checks the cost, and only then acts. The next steps are retraining on separated leaves and testing in a real field."

## 3. How it works

**Server.** It is written in Python with FastAPI. It also serves the dashboard, so everything runs from one address. The main request is `/analyze`: photo in, full result out.

**Sensor link.** A background task reads the board continuously and remembers the latest values. If nothing arrives for 10 seconds, it assumes the link is dead and reconnects.

| Part | Job |
|---|---|
| DHT22 | Temperature and humidity |
| Capacitive probe | Soil moisture |
| MQ-135 | Gas and air quality |
| Two relays | Pump and fan |
| Motor driver | Moves the four-wheel rover |

**Commands.** The server sends light, moderate, full or off. Pest and virus results send nothing to the pump. If one photo holds several leaves, the most urgent decision wins.

**Storage fan.** It turns on above 25 °C, above 95% humidity, or when the gas reading is above 60.

**Dashboard.** It is built with React. The main screens are Home, Disease Detection, Storage Monitoring, Spraying History, Disease Library, Reports, Car Control and Camera Feed. A phone can act as the rover's camera.

**Event log.** Each spray or advisory is written to a file, so actions can be reviewed later.

## 4. Key numbers

| Fact | Value |
|---|---|
| Sensor update | every 2 seconds |
| First photo after starting | about 2 seconds |
| Later photos | under half a second, on our laptop |
| Wait after light / moderate / full spray | 10 / 12 / 15 seconds |
| Pump run per spray | 5 seconds |
| Sensor history kept | 14 days hourly, 60 days daily |
| Automated tests passing | 242 |

**Source for the storage limit:** University of Maine Extension Bulletin #4135, based on a USDA handbook, recommends 90–95% humidity for tomatoes.

## 5. How your part connects

- **Before you:** you deliver the photo to Person 1 and the sensor readings to Persons 2 and 3.
- **You receive:** the name, pictures, severity, stress score and decision.
- **You produce:** the pump command and the screen the farmer sees.

## 6. Your demo moment

Start the app before the presentation, from the `CropGuardianAI-improved` folder on the demo laptop (these notes describe that version):

```
bash scripts/start_demo.sh dry
```

Open http://localhost:8000; the start script prints the password. The photos are in `demo_photos/`. Person 1 shows photo 1 and Person 3 shows photos 3 and 4. You show photo 2 (moderate spray), then 5 (virus, advice only) and 6 (healthy). **Wait 15 seconds after each spray**, or you will see "Spray skipped". Upload one photo beforehand, so the first result isn't slow.

A fresh download from GitHub can't run the demo, because the model files are too large to include.

## 7. Likely questions

**Are these sensor readings live?**
If no board is connected, no: they are simulated, and the start script says so. The same code reads a real board when one is connected.

**Do light, moderate and full release different amounts?**
Not yet. The server sends different commands, but the board currently runs the pump for 5 seconds each time. Different durations are a small next step on the board.

**Is the gas sensor measuring CO2 or ppm?**
No. It sends a raw number that rises with several gases. It needs calibration, and so does the gas limit of 60.

**What if the internet goes down?**
Analysis runs on the local machine, so it doesn't need the internet.

**Is it secure?**
The password is only a demo gate. The server trusts its local network, so real use would need proper logins.

**Has it run on the rover?**
The software supports the board and rover. Our speed figures come from a laptop, so don't quote them for the board.

**Why does storage show an alert in the dry demo?**
Field and storage screens share one set of sensors, and the simulated 36 °C is above the 25 °C storage limit.

## 8. Don't say

- Don't present the home activity feed, notifications or spray history as real. They start with sample entries.
- Don't say the spray amount already changes with severity.
- Don't claim the simulated readings come from a field.
- Don't upload random photos from the audience. Use the six demo photos.

## 9. If you want to look at the code

`api/main.py`, `api/arduino_bridge.py`, `cropguardian/src/App.jsx`, `car_4wd_serial/car_4wd_serial.ino`, `pipeline/warehouse_engine.py`, `scripts/start_demo.sh`
