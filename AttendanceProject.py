import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

images = []
classNames = []
myList = os.listdir('ImagesAttendance')

#iterate through folder and load every image and name into folders
for i in myList:
    curImg = cv2.imread(f'{"ImagesAttendance"}/{i}')
    images.append(curImg)
    classNames.append(os.path.splitext(i)[0])

def findEncodings(images):
    '''Encodes every image in a given list.'''
    encode_list = []
    for img in images:
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(image)[0]
        encode_list.append(encode)
    return encode_list

def markAttendance(name):
    '''Marks name and time arrived based on face.'''
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        if name not in nameList:
            now = datetime.now()
            dtString =  now.strftime('%H: %M: %S')
            f.writelines(f'\n{name}, {dtString}')


markAttendance('Elon')


encodeKnown = findEncodings(images)
print("Encoding Complete")

#activate webcam
cap = cv2.VideoCapture(0)

while True:
    #convert each frame of webcam to RGB
    success, frame = cap.read()
    imgS = cv2.resize(frame, (0, 0), None, 0.25, 0.25)
    img = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    #location of face and encode from webcam
    faceInFrame = face_recognition.face_locations(img)
    encodeCur = face_recognition.face_encodings(img, faceInFrame)


    for encodeFace, faceLoc in zip(encodeCur, faceInFrame):
        #compare face in webcam to list of faces stored in encodeKnown
        matches = face_recognition.compare_faces(encodeKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeKnown, encodeFace)

        #print(faceDis)
        #find minimal difference in face distances
        matchIndex = np.argmin(faceDis)

        #create box and text for finding a matched face
        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            #print(name)
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(frame, (x1, y1 - 35), (x2, y1), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (x1 + 6, y1 - 6), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 2)
            #take attendance when match
            markAttendance(name)



    cv2.imshow('Webcam', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break



