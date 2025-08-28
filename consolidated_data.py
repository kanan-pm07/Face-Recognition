import cv2
import os #to link os path i.e. to access the path
import pickle #take all photos and combine into a zip file
import numpy as np

data_dir = os.path.join(os.getcwd(),'data') 
#to get current working directory of data ; join os to the directory
img_dir = os.path.join(os.getcwd(),'images') # to assess th image


image_data = []
labels = []

for i in os.listdir(img_dir): # i will access  the image
    image = cv2.imread(os.path.join(img_dir,i)) # read the image
    image = cv2.resize(image,(100,100)) 
    image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    image_data.append(image) 
    labels.append(str(i).split("_")[0]) 
    #it will access the name and split the data where it finds _ 
    #it store the name which is at 0 index position
    
image_data = np.array(image_data)    
labels = np.array(labels) 

#print is optional just to check if code is working or not
print(image_data)
print(labels)

import matplotlib.pyplot as plt
plt.imshow(image_data[60],cmap="gray") #print the image at 60 index position
plt.show()


with open(os.path.join(data_dir,"images.p"),'wb') as f: 
    pickle.dump(image_data,f)
#with open -> automatically opens the path
#wb -> write binary
#pickles ko labels file bamayega
    
with open(os.path.join(data_dir,"labels.p"),'wb') as f:
    pickle.dump(labels,f)
    

