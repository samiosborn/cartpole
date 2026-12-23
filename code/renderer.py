"""Pygame drawing, shared by interactive play and headless recording."""

import math

import pygame

from environment import POLE_LENGTH_HALF, TIME_STEP, X_THRESHOLD, Environment

CART_WIDTH = 0.75
CART_HEIGHT = 0.2
POLE_WIDTH = 0.1
VIEW_WIDTH = 2 * X_THRESHOLD + 2 * CART_WIDTH  # Least metres visible across a panel
VIEW_HEIGHT = 3.7  # Least metres visible from top to bottom

BACKGROUND = (250, 250, 248)
TRACK = (190, 190, 185)
BOUNDARY = (120, 122, 126)
CART = (38, 42, 48)
POLE = (214, 93, 58)
TEXT = (38, 42, 48)
MUTED_TEXT = (125, 128, 132)


def draw_panel(surface, state, title, elapsed, subtitle="", ending=""):
    """Draw one cart-pole filling `surface`, which needs no display to exist.

    `ending` says how a finished episode ended, and is shown beside its final time.
    """
    pygame.font.init()
    width, height = surface.get_size()
    scale = min(width / VIEW_WIDTH, height / VIEW_HEIGHT)
    x, theta = state[0], state[2]
    surface.fill(BACKGROUND)

    # Centre the pole's full range vertically; the pivot sits on top of the cart
    pole_length = 2 * POLE_LENGTH_HALF * scale
    pivot = pygame.Vector2(width / 2 + x * scale, height * 0.56 + pole_length / 2)
    cart = pygame.Rect(0, 0, round(CART_WIDTH * scale), round(CART_HEIGHT * scale))
    cart.midtop = (round(pivot.x), round(pivot.y))

    # The track ends where the cart's centre goes out of bounds
    thickness = max(2, round(0.015 * scale))
    left, right = (round(width / 2 + side * X_THRESHOLD * scale) for side in (-1, 1))
    pygame.draw.line(surface, TRACK, (left, cart.centery), (right, cart.centery), thickness)
    for end in (left, right):
        post = pygame.Rect(0, 0, round(0.03 * scale), round(0.4 * scale))
        post.center = (end, cart.centery)
        pygame.draw.rect(surface, BOUNDARY, post, border_radius=post.width // 2)

    pygame.draw.rect(surface, CART, cart, border_radius=round(0.05 * scale))
    along = pygame.Vector2(math.sin(theta), -math.cos(theta))
    across = pygame.Vector2(-along.y, along.x) * (POLE_WIDTH * scale / 2)
    tip = pivot + along * pole_length
    pygame.draw.polygon(surface, POLE, [pivot + across, tip + across, tip - across, pivot - across])
    for end in (pivot, tip):
        pygame.draw.circle(surface, POLE, end, POLE_WIDTH * scale / 2)

    size = round(height * 0.042)
    draw_text(surface, title, size, TEXT, height * 0.08)
    if subtitle:
        draw_text(surface, subtitle, size * 0.7, MUTED_TEXT, height * 0.125)
    clock = f"{ending} at {elapsed:.1f} s" if ending else f"{elapsed:.1f} s"
    draw_text(surface, clock, size, TEXT if ending else MUTED_TEXT, height * 0.175)


def draw_text(surface, text, size, colour, y):
    image = pygame.font.Font(None, round(size * 1.3)).render(text, True, colour)
    surface.blit(image, image.get_rect(center=(surface.get_width() // 2, round(y))))


def play(policy, title, seed=None):
    """Run policy(state) in a window in real time. P pauses, R restarts, Q quits."""
    pygame.init()
    screen = pygame.display.set_mode((960, 540))
    pygame.display.set_caption("CartPole (P: pause, R: restart, Q: quit)")
    clock = pygame.time.Clock()
    steps_per_frame = 2
    env = Environment(seed=seed)
    paused = finished = False

    while True:
        for event in pygame.event.get():
            key = event.key if event.type == pygame.KEYDOWN else None
            if event.type == pygame.QUIT or key == pygame.K_q:
                pygame.quit()
                return
            if key == pygame.K_p:
                paused = not paused
            if key == pygame.K_r:
                env.reset()
                finished = False

        for _ in range(steps_per_frame):
            if not (paused or finished):
                _, _, finished, _ = env.step(policy(env.state))

        draw_panel(screen, env.state, title, env.steps * TIME_STEP)
        pygame.display.flip()
        clock.tick(round(1 / (steps_per_frame * TIME_STEP)))
