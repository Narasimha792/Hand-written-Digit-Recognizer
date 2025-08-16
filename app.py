import pygame
import sys
from pygame.locals import *
import numpy as np
from keras.models import load_model
import cv2

# Constants
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
BOUNDARYINC = 5
IMAGESAVE = False

# Load the trained model
MODEL = load_model('bestmodel.h5')

# Label mapping
LABELS = {
    0: 'ZERO', 1: 'ONE', 2: 'TWO', 3: 'THREE', 4: 'FOUR',
    5: 'FIVE', 6: 'SIX', 7: 'SEVEN', 8: 'EIGHT', 9: 'NINE'
}

# Initialize pygame
pygame.init()
font = pygame.font.Font(None, 36)
pygame.display.set_caption('Digit Recognition')
window_size = (800, 600)
DISPLAYSURF = pygame.display.set_mode(window_size)
screen = DISPLAYSURF
iswriting = False
x_cord = []
y_cord = []
image_cnt = 1
PREDICT = True

# Fill background
DISPLAYSURF.fill(BLACK)

# Main loop
while True:
    for event in pygame.event.get():
        if event.type == QUIT:
            pygame.quit()
            sys.exit()

        if event.type == MOUSEMOTION and iswriting:
            x, y = event.pos
            pygame.draw.circle(screen, WHITE, (x, y), 4, 0)
            x_cord.append(x)
            y_cord.append(y)

        if event.type == MOUSEBUTTONDOWN:
            iswriting = True
            x_cord = []
            y_cord = []

        if event.type == MOUSEBUTTONUP:
            iswriting = False
            number_xcord = sorted(x_cord)
            number_ycord = sorted(y_cord)

            rect_min_x = max(0, number_xcord[0] - BOUNDARYINC)
            rect_max_x = min(window_size[0], number_xcord[-1] + BOUNDARYINC)
            rect_min_y = max(0, number_ycord[0] - BOUNDARYINC)
            rect_max_y = min(window_size[1], number_ycord[-1] + BOUNDARYINC)

            # --- Fixed image capture and conversion ---
            sub_surface = DISPLAYSURF.subsurface((rect_min_x, rect_min_y, rect_max_x - rect_min_x, rect_max_y - rect_min_y))
            img_surface = pygame.Surface((rect_max_x - rect_min_x, rect_max_y - rect_min_y))
            img_surface.blit(sub_surface, (0, 0))
            img_string = pygame.image.tostring(img_surface, 'RGB')
            img_np = np.frombuffer(img_string, dtype=np.uint8).reshape((rect_max_y - rect_min_y, rect_max_x - rect_min_x, 3))
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            if IMAGESAVE:
                cv2.imwrite(f'image{image_cnt}.png', gray)
                image_cnt += 1

            if PREDICT:
                image = cv2.resize(gray, (28, 28))
                image = np.pad(image, (10, 10), 'constant', constant_values=0)
                image = cv2.resize(image, (28, 28)) / 255.0
                image = image.reshape(1, 28, 28, 1)

                prediction = MODEL.predict(image)
                label = str(LABELS[np.argmax(prediction)])
                text = font.render(label, True, RED)

                text_rect = text.get_rect()
                text_rect.left, text_rect.bottom = rect_min_x, rect_max_y

                DISPLAYSURF.blit(text, text_rect)

        if event.type == KEYDOWN:
            if event.unicode == "c":
                DISPLAYSURF.fill(BLACK)

    pygame.display.update()





