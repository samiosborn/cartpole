"""Pygame drawing, shared by interactive play and headless recording."""

import math

import pygame

from environment import POLE_LENGTH_HALF, TIME_STEP, X_THRESHOLD, Environment

CART_WIDTH = 0.75
CART_HEIGHT = 0.2
POLE_WIDTH = 0.1
VIEW_WIDTH = 2 * X_THRESHOLD + 2 * CART_WIDTH  # Least metres visible across a panel
VIEW_HEIGHT = 3.7  # Least metres visible from top to bottom

WINDOW_SIZE = (1280, 720)
STEPS_PER_FRAME = 2  # 50 frames per second

BACKGROUND = (250, 250, 248)
TRACK = (190, 190, 185)
BOUNDARY = (120, 122, 126)
CART = (38, 42, 48)
POLE = (214, 93, 58)
TEXT = (38, 42, 48)
MUTED_TEXT = (125, 128, 132)


def draw_panel(surface, state, title, elapsed, subtitle="", ending="", details=""):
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
    if details:
        draw_text(surface, details, size * 0.8, MUTED_TEXT, height * 0.225)


def draw_text(surface, text, size, colour, y):
    image = pygame.font.Font(None, round(size * 1.3)).render(text, True, colour)
    surface.blit(image, image.get_rect(center=(surface.get_width() // 2, round(y))))


def play(players, seed=0, max_steps=None):
    """Run (title, policy) pairs side by side in a window, in real time.

    Every panel starts from the same state, given by the seed. P pauses, R restarts with the
    next seed and Q quits.
    """
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    clock = pygame.time.Clock()
    width = WINDOW_SIZE[0] // len(players)
    envs = [Environment(max_steps) for _ in players]
    paused = restart = False
    endings = start_all(envs, seed)

    while True:
        for event in pygame.event.get():
            key = event.key if event.type == pygame.KEYDOWN else None
            if event.type == pygame.QUIT or key == pygame.K_q:
                pygame.quit()
                return
            paused ^= key == pygame.K_p
            restart |= key == pygame.K_r
        if restart:
            seed += 1
            endings = start_all(envs, seed)
            paused = restart = False

        for i, (title, policy) in enumerate(players):
            env = envs[i]
            for _ in range(STEPS_PER_FRAME):
                if not (paused or endings[i]):
                    state, _, terminated, truncated = env.step(policy(env.state))
                    endings[i] = describe_ending(state, terminated, truncated)
            x, _, theta, _ = env.state
            draw_panel(
                screen.subsurface((i * width, 0, width, WINDOW_SIZE[1])), env.state, title,
                env.steps * TIME_STEP, ending=endings[i],
                details=f"Pole {math.degrees(theta):+.1f}\N{DEGREE SIGN}   Cart {x:+.2f} m",
            )

        status = "PAUSED, " if paused else ""
        pygame.display.set_caption(
            f"CartPole: {status}seed {seed} (P: pause, R: restart with a new seed, Q: quit)"
        )
        pygame.display.flip()
        clock.tick(round(1 / (STEPS_PER_FRAME * TIME_STEP)))


def start_all(envs, seed):
    """Give every environment the same initial state. Returns their endings, all empty."""
    for env in envs:
        env.reset(seed)
    return [""] * len(envs)


def describe_ending(state, terminated, truncated=False):
    """How an episode ended, or an empty string if it is still running."""
    if terminated:
        return "Left the track" if abs(state[0]) > X_THRESHOLD else "Pole fell"
    return "Finished" if truncated else ""
