import pygame

CELL = 56
KEYS = {
    pygame.K_UP: (0, -1),
    pygame.K_DOWN: (0, 1),
    pygame.K_LEFT: (-1, 0),
    pygame.K_RIGHT: (1, 0),
}


def open_window(game):
    pygame.display.init()
    pygame.font.init()
    return pygame.display.set_mode((game.width * CELL, game.height * CELL))


def draw_cell(screen, x, y, color):
    rect = (x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2)
    pygame.draw.rect(screen, color, rect)


def draw_snake(screen, game):
    snake = game.snake
    green = (34, 197, 94)
    dark_green = (21, 128, 61)
    edge = 3

    for i, (x, y) in enumerate(snake):
        left, top = x * CELL, y * CELL
        pygame.draw.rect(screen, green, (left, top, CELL, CELL))

        connected = set()
        if i > 0:
            connected.add(snake[i - 1])
        if i + 1 < len(snake):
            connected.add(snake[i + 1])

        edges = (
            ((x, y - 1), (left, top, CELL, edge)),
            ((x, y + 1), (left, top + CELL - edge, CELL, edge)),
            ((x - 1, y), (left, top, edge, CELL)),
            ((x + 1, y), (left + CELL - edge, top, edge, CELL)),
        )
        for neighbor, rect in edges:
            if neighbor not in connected:
                pygame.draw.rect(screen, dark_green, rect)

    x, y = snake[0]
    dx, dy = game.direction
    front = CELL // 4
    spacing = CELL // 6
    eye_x = x * CELL + CELL // 2 + dx * front
    eye_y = y * CELL + CELL // 2 + dy * front
    eye_size = CELL // 7
    eye = pygame.Rect(0, 0, eye_size, eye_size)

    for side in (-1, 1):
        eye.center = (eye_x - dy * spacing * side, eye_y + dx * spacing * side)
        pygame.draw.rect(screen, (0, 0, 0), eye)


def draw_game_over(screen, game, manual):
    shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    shade.fill((0, 0, 0, 165))
    screen.blit(shade, (0, 0))

    width, height = screen.get_size()
    scale = min(1.0, width / 220, height / 120)
    title_font = pygame.font.Font(None, round(44 * scale))
    title_font.set_bold(True)
    hint_font = pygame.font.Font(None, round(24 * scale))

    label = {"win": "You Win", "time_out": "Time Out"}.get(game.reason, "Game Over")
    title = title_font.render(label, True, (248, 250, 252))
    hint = hint_font.render("press R to restart" if manual else "Episode finished",
                            True, (203, 213, 225))
    gap = round(8 * scale)
    text_height = title.get_height() + gap + hint.get_height()
    title_rect = title.get_rect(midtop=(width // 2, (height - text_height) // 2))
    hint_rect = hint.get_rect(midtop=(width // 2, title_rect.bottom + gap))
    screen.blit(title, title_rect)
    screen.blit(hint, hint_rect)


def draw(screen, game, manual=False):
    screen.fill((17, 24, 39))
    for y in range(game.height):
        for x in range(game.width):
            draw_cell(screen, x, y, (31, 41, 55))

    draw_snake(screen, game)

    if game.food is not None:
        x, y = game.food
        draw_cell(screen, x, y, (251, 113, 133))

    if game.game_over or game.is_timed_out:
        draw_game_over(screen, game, manual)
    pygame.display.set_caption(f"Snake | Score {len(game.snake) - 1}")
    pygame.display.flip()


class Renderer:
    def __init__(self, game):
        self.screen = open_window(game)
        self.clock = pygame.time.Clock()
        self.running = True

    def render(self, game):
        if not self.running:
            return False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.running = False
        if not self.running:
            self.close()
            return False
        draw(self.screen, game)
        self.clock.tick(game.fps)
        return True

    def close(self):
        self.running = False
        pygame.font.quit()
        pygame.display.quit()


def run(width, height):
    from game import SnakeGame, STRAIGHT, TURN_LEFT, TURN_RIGHT

    game = SnakeGame(width, height)
    game.reset()
    screen = open_window(game)
    try:
        draw(screen, game, manual=True)
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                break
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                break
            if event.key == pygame.K_r:
                game.reset()
            elif event.key in KEYS and not (game.game_over or game.is_timed_out):
                target = KEYS[event.key]
                dx, dy = game.direction
                if target == (-dx, -dy):
                    continue
                action = (STRAIGHT if target == (dx, dy) else
                          TURN_RIGHT if target == (-dy, dx) else TURN_LEFT)
                game.step(action)
            else:
                continue
            draw(screen, game, manual=True)
    finally:
        pygame.font.quit()
        pygame.display.quit()


if __name__ == "__main__":
    run(5, 5)
