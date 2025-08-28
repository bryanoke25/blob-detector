import cv2
import numpy as np

image = cv2.imread("blobs.jpg", 0)

params = cv2.SimpleBlobDetector_Params()
#filtering by area
params.filterByArea = True
params.minArea = 100

#filtering by circularity
params.filterByCircularity = True
params.minCircularity = 0.9

#filtering by convexity
params.filterByConvexity = True
params.minConvexity = 0.2

#filtering by inertia
params.filterByInertia = True
params.minInertiaRatio = 0.01

#create a detector with params
detector = cv2.SimpleBlobDetector_create(params)

#detect blobs
keypoints = detector.detect(image)

#draw  blobs on the image

blank = np.zeros((1, 1))
blobs = cv2.drawKeypoints(image, keypoints, blank, (255, 150, 40), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

number_of_blobs = len(keypoints)
text = f"total number of blobs: {number_of_blobs}"
cv2.putText(blobs, text, (20, 550), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 235, 178), 2)

cv2.imshow("only the circular blobs", blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()