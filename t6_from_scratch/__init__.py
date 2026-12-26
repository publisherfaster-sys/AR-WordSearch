"""T6 - four OpenCV building blocks rebuilt with NumPy only.

    homography.py   DLT with coordinate normalisation, RANSAC
    warping.py      inverse warping with bilinear interpolation
    matching.py     normalised cross-correlation (NCC)
    morphology.py   erosion, dilation, opening, closing, connected components

None of these modules imports cv2. compare.py is the only file that does: it
runs both versions on the project's own images and checks the difference.
"""
