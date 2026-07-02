"""Download the two detection model files (~34 MB total) into models/."""
import os, urllib.request

FILES = {
    "face_res10.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    "face_res10.prototxt":   "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "mobilenet_ssd.caffemodel": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel",
    "mobilenet_ssd.prototxt":   "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
}
os.makedirs("models", exist_ok=True)
for name, url in FILES.items():
    dst = os.path.join("models", name)
    if os.path.exists(dst):
        print("already have", name); continue
    print("downloading", name, "...")
    urllib.request.urlretrieve(url, dst)
print("done — run: python app.py")
