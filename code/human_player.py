"""Balance the pole yourself with the left and right arrow keys."""

import pygame

from renderer import play


def keyboard_policy(state):
    """Unlike the agents, a human may also apply no force."""
    keys = pygame.key.get_pressed()
    return int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])


if __name__ == "__main__":
    play([("Human", keyboard_policy)])
