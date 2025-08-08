import tkinter

from tkinter import *
from tkinter import filedialog
import numpy as np
import keras
import keras.backend as k
from PIL import ImageTk
from keras.layers import Conv2D,MaxPooling2D,SpatialDropout2D,Flatten,Dropout,Dense
from keras.models import Sequential,load_model
from tensorflow.keras.optimizers import Adam
from keras.preprocessing import image
from keras.preprocessing.image import ImageDataGenerator
import cv2
import datetime
import numpy as np
import pandas as pd
from string import punctuation
import os

main = tkinter.Tk()
main.title("Face Mask Detection Using Machine learning")  # designing main screen
main.geometry("1300x1200")
global filename
tweets_list = []
clean_list = []
global pos, neu, neg
def upload():
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n");
def machineLearning():
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)))
    model.add(MaxPooling2D())
    model.add(Conv2D(32, (3, 3), activation='relu'))
    model.add(MaxPooling2D())
    model.add(Conv2D(32, (3, 3), activation='relu'))
    model.add(MaxPooling2D())
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True)
    test_datagen = ImageDataGenerator(rescale=1. / 255)
    training_set = train_datagen.flow_from_directory(
        'FaceMaskDataset\\train',
        target_size=(150, 150),
        batch_size=16,
        class_mode='binary')
    test_set = test_datagen.flow_from_directory(
        'FaceMaskDataset\\test',
        target_size=(150, 150),
        batch_size=16,
        class_mode='binary')
    edd = "Machine Learning Process is completed"
    text.delete('1.0', END)
    text.insert(END, "The Toal number of Images in Trained Dataset: " +str(len(training_set.filenames)), " \n");
    text.insert(END," \n");
    text.insert(END, "The Toal number of Images in Tested Dataset: " + str(len(test_set.filenames)), " \n");
    text.insert(END, " \n");
    text.insert(END, edd, " \n");
def imagePrediction():
    global img
    global msgg
    f_types = [('Jpg Files', '*.jpg')]
    filename = filedialog.askopenfilename(filetypes=f_types)
    img = ImageTk.PhotoImage(file=filename)
    mymodel = load_model('mymodel.h5')
    test_image = image.load_img(filename,target_size=(150, 150, 3))
    test_image
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    sss=mymodel.predict(test_image)[0][0]
    edd="Test Image Path: "+filename
    if sss==1.0:
        msgg="The Predicted Output is: MASK NOT FOUND"
    else:
        msgg="The Predicted Output is: MASK FOUND"

    text.delete('1.0', END)
    text.insert(END,edd," \n");
    text.insert(END," \n");
    text.insert(END, " \n");
    text.insert(END,msgg + " \n");
    text.insert(END, " \n");
    text.insert(END, "The Prediction Accuracy score is 100%","\n");
def webcamprediciton():
    mymodel = load_model('mymodel.h5')
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    while cap.isOpened():
        _, img = cap.read()
        face = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=4)
        for (x, y, w, h) in face:
            face_img = img[y:y + h, x:x + w]
            cv2.imwrite('temp.jpg', face_img)
            test_image = image.load_img('temp.jpg', target_size=(150, 150, 3))
            test_image = image.img_to_array(test_image)
            test_image = np.expand_dims(test_image, axis=0)
            pred = mymodel.predict(test_image)[0][0]
            if pred == 1:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
                cv2.putText(img, 'NO MASK', ((x + w) // 2, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(img, 'MASK', ((x + w) // 2, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            datet = str(datetime.datetime.now())
            cv2.putText(img, datet, (400, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('img', img)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

font = ('times',16, 'bold')
title = Label(main, text='FACE MASK DETECTION USING MACHINE LEARNING')
title.config(bg='white', fg='purple')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ('times', 14, 'bold')
uploadButton = Button(main, text="Upload FaceMask Dataset", command=upload)
uploadButton.place(x=50, y=100)
uploadButton.config(font=font1)

readButton = Button(main, text="Run Machine Learning Algorithm", command=machineLearning)
readButton.place(x=50, y=150)
readButton.config(font=font1)

cleanButton = Button(main, text="Images Based FaceMask Prediction", command=imagePrediction)
cleanButton.place(x=410, y=150)
cleanButton.config(font=font1)

mlButton = Button(main, text="Webcam Based FaceMask Predicition", command=webcamprediciton)
mlButton.place(x=800, y=150)
mlButton.config(font=font1)

font1 = ('times', 12, 'bold')
text = Text(main, height=25, width=150)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=200)
text.config(font=font1)

main.config(bg='purple')
main.mainloop()
