import os
import sys
import time

# callout variables
developer = "robbiejr"

# main functions
user_input = input("start server?:")
if user_input == ("no"):
    sys.exit(1)
if user_input == ("yes"):
    print("starting server in 5 seconds...")
    time.sleep(5)
os.system("python -m http.server 8000")
if True:
    print("started successfully!")
    print("Go to Google Chrome and type in your Local Address with the port 8000")
sys.exit(1)

# main config
if __name__ == "__main__":
  print("execution in progress", "Done successfully by: ", developer)
