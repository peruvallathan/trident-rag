# NodeMCU ESP8266 Setup Guide

## Overview
The NodeMCU is a low-cost development board built around the ESP8266 Wi-Fi microcontroller. It runs at 3.3 volts, has 4 MB of flash and exposes 11 usable GPIO pins. It is popular for home automation and sensor projects.

## Flashing firmware
Connect the board over USB and install the CH340 driver if your computer does not detect it. Use esptool to erase the flash first with the command `esptool.py erase_flash`, then write the new firmware at address 0x00000. Flashing at a baud rate of 115200 is the safest choice; higher speeds often fail on cheap cables.

## Connecting to Wi-Fi
In the Arduino IDE, include the ESP8266WiFi library and call WiFi.begin with your SSID and password. The board only supports 2.4 GHz networks, so a 5 GHz-only router will never connect. After connecting, WiFi.localIP returns the address assigned by DHCP. If the connection fails after thirty seconds, call WiFi.disconnect and try again.

## Pin reference
The onboard LED is attached to pin D4 (GPIO2) and is active-low, which means writing LOW turns it on. Pin A0 is the only analog input and accepts a maximum of 1.0 volt on a bare ESP8266 chip, although the NodeMCU board includes a divider that raises this to 3.3 volts. Pins D0 to D8 support digital input and output; D0 cannot generate PWM.

## Troubleshooting
If the board reboots repeatedly with a message about a watchdog timer reset, your loop is blocking for too long; add a call to yield or delay(0) inside long loops. If uploads fail with "espcomm_upload_mem failed", hold the FLASH button while the upload starts.
