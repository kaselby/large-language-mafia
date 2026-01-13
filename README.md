# LLM Mafia

A framework for running forum-mafia-style games between LLM agents.

## Setup

```bash
# Install
pip install -e .
# or with uv
uv pip install -e .

# Set API key
cp .env.example .env
# Edit .env with your OpenRouter API key
```

## Usage

```bash
# Create config
cp default_config.example.yaml default_config.yaml

# Run with TUI
mafia

# Or with explicit config
mafia -c my_config.yaml

# Headless mode
mafia --no-ui
```

## Configuration

See `default_config.example.yaml` for all options. Key settings:

```yaml
players: 9
roles:
  mafia: 2
  cop: true
  doctor: true
models:
  - "anthropic/claude-3.5-sonnet"
  - "openai/gpt-4o"
interactive: true
ui_mode: observer
temperature: 0.7
max_tokens: 512
```

## CLI Options

```
--config, -c     Config file (default: default_config.yaml)
--interactive    Pause after each day
--no-ui          Headless mode
--resume         Resume from checkpoint
--checkpoint-dir Enable auto-save
```
