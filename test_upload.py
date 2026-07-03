import requests

url = "http://127.0.0.1:5000/upload"

with open("test.jpg", "rb") as f:
    files = {
        "image": f
    }

    response = requests.post(url, files=files)

print(response.json())