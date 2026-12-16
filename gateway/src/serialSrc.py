import serial  # pyserial


class SerialSource:
    def __init__(self, port, baudrate=115200):
        self.port = port
        self.baudrate = baudrate
        self.ser = serial.Serial(port, baudrate, timeout=2)

    def reconnect(self):
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = serial.Serial(self.port, self.baudrate, timeout=2)

    def read(self):
        """Read one line; return empty string on timeout."""
        return self.ser.readline().decode("utf-8", errors="ignore").strip()

    def write(self, cmd):
        self.ser.write((cmd.strip() + "\n").encode("utf-8"))

