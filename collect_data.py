import cv2
import urllib
import numpy as np

classifier = cv2.CascadeClassifier(r"C:/Users/Kanan/OneDrive/Desktop/Face Recognization/Face Recognization/haarcascade_frontalface_default.xml")

url = "http://192.168.31.51:8080/shot.jpg"


data = []  #store the data

while len(data) < 100:
    
    
    image_from_url = urllib.request.urlopen(url)  #send request to url to open
    frame = np.array(bytearray(image_from_url.read()),np.uint8)  #read this line from right to left
    frame = cv2.imdecode(frame,-1)   #-1 means to provide the image as it is taken by you
    
    face_points = classifier.detectMultiScale(frame,1.3,5)  
    #1.3(scale factor) ; 
    #1.3 -> 1/1.3 (jo result aayega jo hai 77% utna time scale karega mtlb zoom aur agar clarity nahi hua to phir se 0.77/1.3 ka value jitna scale krega)
    #5 -> it will take 5 boxes to capture because you might be moving in real life here and there
    
    if len(face_points)>0:
        for x,y,w,h in face_points: 
            face_frame = frame[y:y+h+1,x:x+w+1]
            cv2.imshow("Only face",face_frame) #only face will be shown
            if len(data)<=100:
                print(len(data)+1,"/100")
                data.append(face_frame)
                break
    cv2.putText(frame, str(len(data)),(100,100),cv2.FONT_HERSHEY_SIMPLEX,5,(0,0,255))
    """
    first it will take the frame
    change the data into string
    (100,100) -> it will display at this coordinate
    cv2.FONT_HERSHEY_SIMPLEX - type of font
    5 -> thickness
    (0,0,255) -> to get the color
    """
    cv2.imshow("frame",frame)
    if cv2.waitKey(30) == ord("q"): #in every 30ms it will change its frame; q is used to quit loop
        break
cv2.destroyAllWindows()

#below part is used to save the data above part is used to capture the image        
if len(data)== 100:
    name = input("Enter Face holder name : ")
    for i in range(100):
        cv2.imwrite("images/"+name+"_"+str(i)+".jpg",data[i]) #eg. Kanan_1, Kanan_2....upto 100
    print("Done")
else:
    print("need more data")
        
    

