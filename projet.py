                                                    # Projet Développement Informatique Léopold GIRAUD 2023-2024

import cv2
import numpy as np
import matplotlib as plt
import time 


# Chargement de la vidéo
video_capture = cv2.VideoCapture(r'C:\Users\girau\ENSISA\3A\Dev_informatique\Projet_vsc\video_projet_2.mp4')

w_vid= int(video_capture.get(3))
h_vid = int(video_capture.get(4))
print("w: ", w_vid,"h: ",h_vid)

if not video_capture.isOpened():
    print("Erreur lors de l'ouverture")
    exit()

# dimensions de la fenêtre d'affichage pour la vidéo originale et les histogrammes(480p)
if (w_vid > 2000) & (h_vid > 1500): # si taille de la vidéo lourde (3840*2160 video bateau)
    new_width = int(w_vid/8)  
    new_height = int(h_vid/8) 
else :                              # si taille de la vidéo "légère" (1920*1440 video maison)
    new_width = 854
    new_height = 480

print(new_width,new_height) # affichage dimensions 

start_fps=time.time() # calcul du temps d'execution du programme 
while True: 
    
    # Paramètres de la vidéo
    ret,frame =video_capture.read()
    
    print("frame: ",frame)
    if not ret:
        break
    
    ### Modification de l'image originale ###

    # modification de l'intensité des trois canaux RGB
    # /!\ ATTENTION cette opération augmente fortement le temps de calcul des histogrammes (surtout pour la vidéo du bateau)
    # intensity_gain = 1
    # frame = (intensity_gain*frame).astype("uint8") 
    
    # modification de l'intensité du canal bleu pour avoir une image sépia 
    frame[:,:,0]=(frame[:,:,0]*0.7).astype("uint8") # convertir en uint car frame*0.7 = float  
    
    # modification de la luminosité 
    brightness_gain = 1     # choisir brightness_gain >=0 (grande valeur)
    contrast_gain = 1       # choisir contrast_gain >=0 (autour de 10)
    frame = cv2.convertScaleAbs(frame, alpha=contrast_gain, beta=brightness_gain)

    # Affichage de la vidéo originale
    resized_frame = cv2.resize(frame, (new_width, new_height),0,0,cv2.INTER_AREA)
    cv2.imshow('Original Video', resized_frame)

    # Dimension d'une frame 
    fr_height, fr_width, _ = frame.shape
    
    
    # Résolution
    bins = 256
    
    # Initialisation histogrammes pour chaque canal : tableaux de taille new_widthx256
    hist_r = np.zeros((new_width, bins,3),dtype=np.uint8) 
    hist_g = np.zeros((new_width, bins,3),dtype=np.uint8)
    hist_b = np.zeros((new_width, bins,3),dtype=np.uint8)
    
    ### Création des histogrammes colonne par colonne pour chaque frame ###
    if (w_vid > 2000) & (h_vid > 1500):
        pas = 2 # pas de 2 pour faire les histogrammes d'1 colonne sur 2
    else :
        pas =1  # pas de 1 pour faire les histogrammes de chaque colonne

    for i in range (0,new_width,pas): 
        hist_b[i,:,0]= cv2.calcHist([frame[:, i, 0]],[0],None,[bins],[0,256]).flatten() # flatten() permet de convertir un tableau multidimensionnel (comme une image en niveaux de gris) en un tableau unidimensionnel (ici permet de réduire la dimension de l'image)
        hist_g[i,:,1]= cv2.calcHist([frame[:, i, 1]],[0],None,[bins],[0,256]).flatten() 
        hist_r[i,:,2]= cv2.calcHist([frame[:, i, 2]],[0],None,[bins],[0,256]).flatten() 
    
    
    # Normalistion des histogrammes pour chaque canal
    hist_b = cv2.normalize(hist_b, None, 0, 255, cv2.NORM_MINMAX)
    hist_g = cv2.normalize(hist_g, None, 0, 255, cv2.NORM_MINMAX)
    hist_r = cv2.normalize(hist_r, None, 0, 255, cv2.NORM_MINMAX)

    # Concaténation des 3 histogrammes
    hist_color = np.concatenate((hist_r,hist_g,hist_b),axis=1)
    
    # Ajustement de la luminosité pour un meilleur rendu des couleurs
    hist_color = cv2.convertScaleAbs(hist_color, alpha=3, beta=2)
    
    # alpha : appliqué à chaque pixel de l'image: augmente la luminosité globale de l'image
    # beta : ajouté à chaque pixel après l'application de alpha : ajuste le niveau de luminosité globale de l'image

    ### Affichage des histogrammes ###
    hist_color = cv2.rotate(hist_color,cv2.ROTATE_90_CLOCKWISE)     # affichage dans le bon sens 
    resized_hist = cv2.resize(hist_color, (new_width, new_height))  # redimesionnement de la fenêtre des histogrammes 
    cv2.imshow('Histogrammes RGB',hist_color)
    

    # Intérruption du programme si on tape une touche 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

endtime_fps=time.time()             # calcul du temps d'execution du programme 
diff_fps=endtime_fps-start_fps      # calcul du temps d'execution du programme 
print("Temps execution:",diff_fps)  # affichage du temps d'execution du programme 
    
# Libérer les ressources
video_capture.release()
cv2.destroyAllWindows()
