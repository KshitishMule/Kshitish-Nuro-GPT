import RPi.GPIO as GPIO
from time import sleep

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

# Motor A
ENA = 17
IN1 = 27
IN2 = 22

# Motor B
ENB = 18
IN3 = 23
IN4 = 24

for pin in [ENA, IN1, IN2, ENB, IN3, IN4]:
    GPIO.setup(pin, GPIO.OUT)

pwmA = GPIO.PWM(ENA, 100)
pwmB = GPIO.PWM(ENB, 100)
pwmA.start(0)
pwmB.start(0)

def forward(speed=60):
    pwmA.ChangeDutyCycle(speed)
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH)
    pwmB.ChangeDutyCycle(speed)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH)

def backward(speed=60):
    pwmA.ChangeDutyCycle(speed)
    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)
    pwmB.ChangeDutyCycle(speed)
    GPIO.output(IN3, GPIO.HIGH)
    GPIO.output(IN4, GPIO.LOW)

def stop():
    pwmA.ChangeDutyCycle(0)
    pwmB.ChangeDutyCycle(0)

try:
    print("Forward...")
    forward(60)
    sleep(2)

    print("Backward...")
    backward(60)
    sleep(2)

    print("Stop.")
    stop()

finally:
    pwmA.stop()
    pwmB.stop()
    GPIO.cleanup()
