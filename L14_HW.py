import cv2
import numpy as np

def apply_filter(image, ftype):
    img = image.copy()
    if ftype == "redtint":
        img[:,:,1] = img[:,:,0] = 0
    elif ftype == "green_tint":
        img[:,:,0] = img[:,:,2] = 0
    elif ftype == "blue_tint":
        img[:,:,1] = img[:,:,2] = 0
    elif ftype == "sobel":
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_64F,1,0,ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F,0,1,ksize=3)
        sob = cv2.bitwise_or(sx.astype('uint8'), sy.astype('uint8'))
        img = cv2.cvtColor(sob,cv2.COLOR_GRAY2BGR)
    elif ftype == "canny":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        can = cv2.Canny(gray,100,200)
        img = cv2.cvtColor(can, cv2.COLOR_GRAY2BGR)
    elif ftype == "laplacian":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap = np.uint8(np.absolute(lap))
        img = cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR)
    elif ftype == "prewitt":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kernelx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
        kernely = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
        px = cv2.filter2D(gray,-1,kernelx)
        py = cv2.filter2D(gray,-1,kernely)
        pre = cv2.bitwise_or(px,py)
        img = cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)
    elif ftype == "roberts":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kernelx = np.array([[1,0],[0,-1]])
        kernely = np.array([[0,1],[-1,0]])
        rx = cv2.filter2D(gray,-1,kernelx)
        ry = cv2.filter2D(gray,-1,kernely)
        rob = cv2.bitwise_or(rx,ry)
        img = cv2.cvtColor(rob, cv2.COLOR_GRAY2BGR)
    elif ftype == "cartoon":
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray,5)
        edges = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9,9)
        color = cv2.bilateralFilter(image,9,300,300)
        img = cv2.bitwise_and(color,color,mask=edges)
    return img

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("UNABLE TO OPEN CAMERA")
        return
    ftype = "original"
    print("Keys: r = Red, g = Green, b = Blue, s = Sobel, c = Canny, l = Laplacian, p = Prewitt, o = Roberts, t = Cartoon, q = Quit")
    while True:
        ret,frame = cap.read()
        if not ret:
            print("UNABLE TO RECEIVE FRAME")
            break
        out = apply_filter(frame,ftype)
        cv2.imshow("Filter" , out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            ftype = "redtint"
        elif key == ord('g'):
            ftype = "green_tint"
        elif key == ord('b'):
            ftype = "blue_tint"
        elif key == ord('s'):
            ftype = "sobel"
        elif key == ord('c'):
            ftype = "canny"
        elif key == ord('l'):
            ftype = "laplacian"
        elif key == ord('p'):
            ftype = "prewitt"
        elif key == ord('o'):
            ftype = "roberts"
        elif key == ord('t'):
            ftype = "cartoon"
        elif key == ord('q'):
            print("EXITING...")
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()