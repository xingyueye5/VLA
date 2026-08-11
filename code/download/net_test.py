import urllib.request, socket
socket.setdefaulttimeout(8)
for url in ["https://huggingface.co", "https://hf-mirror.com"]:
    try:
        code = urllib.request.urlopen(url).status
        print(url, "OK", code)
    except Exception as e:
        print(url, "FAIL", type(e).__name__, str(e)[:80])
