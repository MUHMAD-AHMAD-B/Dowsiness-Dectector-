#!/usr/bin/env python
# coding: utf-8

# In[2]:


import cv2
import os
from keras.models import load_model
import numpy as np
from pygame import mixer
import time


# In[3]:


time.sleep(2)


mixer.init()
sound = mixer.Sound('alarm.wav')

face = cv2.CascadeClassifier('haarcascade_frontalface_alt.xml')  # to dettect face and eyes using cv
leye = cv2.CascadeClassifier('haarcascade_lefteye_2splits.xml')
reye = cv2.CascadeClassifier('haarcascade_righteye_2splits.xml')

lbl = ['Close', 'Open']

model = load_model('cnnCat2.h5')
path = os.getcwd()
cap = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_COMPLEX_SMALL
count = 0
score = 0
thicc = 2
rpred = [99]
lpred = [99]


# In[4]:


while (True):
    ret, frame = cap.read()  # reading captyre img
    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
    left_eye = leye.detectMultiScale(gray)
    right_eye = reye.detectMultiScale(gray)

    cv2.rectangle(frame, (0, height - 50), (200, height), (0, 0, 0), thickness=cv2.FILLED)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)

    for (x, y, w, h) in right_eye:
        r_eye = frame[y:y + h, x:x + w]
        count = count + 1
        r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
        r_eye = cv2.resize(r_eye, (24, 24))
        r_eye = r_eye / 255
        r_eye = r_eye.reshape(24, 24, -1)
        r_eye = np.expand_dims(r_eye, axis=0)

        rpred = model.predict(r_eye)
        # print(rpred.shape)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (10, 10, 10), 1)
        if (rpred[0, 0] < 0.5):
            lbl = 'Open'
            print(lbl, "right")
        if (rpred[0, 0] > 0.5):
            lbl = 'Closed'
            print(lbl, "right")
        # sum=rpred[0,0]+rpred[0,1]
        print("right eye values", rpred[0, 0])
        break

    for (x, y, w, h) in left_eye:
        l_eye = frame[y:y + h, x:x + w]
        count = count + 1
        l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
        l_eye = cv2.resize(l_eye, (24, 24))
        l_eye = l_eye / 255
        l_eye = l_eye.reshape(24, 24, -1)
        l_eye = np.expand_dims(l_eye, axis=0)
        lpred = model.predict(l_eye)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (10, 10, 10), 1)
        if (lpred[0, 0] < 0.5):
            lbl = 'Open'
            print(lbl, "left")
        if (lpred[0, 0] > 0.5):
            lbl = 'Closed'
            print(lbl, "left")
        # sum1 = lpred[0, 0] + lpred[0, 1]
        print("left eye values", lpred[0, 0])


        if (rpred[0,0] > 0.5 and lpred[0,0] > 0.5):
            score = score + 1
            cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
        # if(rpred[0]==1 or lpred[0]==1):
        else:
            score = score - 1
            cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

        #ser.write(b'H')

        if (score < 0):
            score = 0
        cv2.putText(frame, 'Score:' + str(score), (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
        if (score > 15):
            # person is feeling sleepy so we beep the alarm
            cv2.imwrite(os.path.join(path, 'image.jpg'), frame)
            try:
                sound.play()

            except:  # isplaying = False
                pass
            #---------------------------------------------------------------------------------------------------------
            if (thicc < 16):
                thicc = thicc + 2
           #     ser.write(b'H')
            else:
                thicc = thicc - 2
            #    ser.write(b'L')
                if (thicc < 2):
                    thicc = 2
            cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thicc)
            break



    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
#ser.close()
exit()


# In[ ]:




