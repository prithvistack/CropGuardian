#!/usr/bin/env python3
"""Stands in for the Arduino when no board is connected: sends SIMULATED sensor readings
on the port the backend listens to and prints the commands it receives. Cool, humid
weather by default, which favours late blight.

Usage (from the project root):
    .venv/bin/python scripts/simulate_sensors.py [--temperature 20 --humidity 90 --soil 65 --gas 40]
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import threading
import time

PUMP_SECONDS = 3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--temperature", type=float, default=20)
    p.add_argument("--humidity", type=float, default=90)
    p.add_argument("--soil", type=float, default=65)
    p.add_argument("--gas", type=int, default=40)
    p.add_argument("--port", type=int, default=7500)
    args = p.parse_args()
    state = {"pump_until": 0.0, "fan": False}

    def receive(connection: socket.socket) -> None:
        try:
            while data := connection.recv(1024):
                for command in data.decode(errors="ignore").split():
                    if command.startswith("SPRAY"):
                        print(f"[simulated board] {command}", flush=True)
                        state["pump_until"] = 0 if command == "SPRAY_OFF" else time.time() + PUMP_SECONDS
                    elif command.startswith("FAN"):
                        state["fan"] = command == "FAN_ON"
        except OSError:
            pass

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen()
    print(f"[simulated board] SIMULATED sensor readings on port {args.port}", flush=True)
    while True:
        connection, _ = server.accept()
        threading.Thread(target=receive, args=(connection,), daemon=True).start()
        try:
            while True:
                reading = {"temperature": round(args.temperature + random.uniform(-0.3, 0.3), 1),
                           "humidity": round(args.humidity + random.uniform(-1, 1), 1),
                           "soil_moisture": round(args.soil + random.uniform(-0.5, 0.5), 1), "gas_level": args.gas,
                           "fan_state": state["fan"], "pump_state": time.time() < state["pump_until"]}
                connection.sendall((json.dumps(reading) + "\n").encode())
                time.sleep(2)
        except OSError:
            connection.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
