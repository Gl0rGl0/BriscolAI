"""play_cli.py - Interactive CLI for 4-Player Briscola match against AI.

Setup:
- Player 0: Human Player (You)
- Player 1: AI Opponent 1 (East)
- Player 2: AI Partner (North)
- Player 3: AI Opponent 2 (West)
Team 0 = [Player 0, Player 2]
Team 1 = [Player 1, Player 3]
"""

import os
import sys
import time
import argparse
from typing import Optional, List

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import torch

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt

from engine import (
    BriscolaEngine,
    ALL_CARD_POINTS,
    ALL_CARD_SUITS,
    SUIT_NAMES,
    SUIT_SYMBOLS,
    RANK_NAMES,
    card_to_string,
)
from environment import BriscolaVectorEnv
from models import Actor


console = Console()

SUIT_COLORS = ["yellow", "red", "cyan", "green"]
PLAYER_NAMES = [
    "You (Player 0)",
    "AI Opponent 1 (Player 1)",
    "AI Partner (Player 2)",
    "AI Opponent 2 (Player 3)",
]
PLAYER_COLORS = ["bright_green", "bright_red", "bright_cyan", "bright_magenta"]


def format_card(card_id: int) -> str:
    """Format card with color markup for rich console."""
    if card_id < 0 or card_id >= 40:
        return "[dim]Empty[/dim]"
    suit = card_id // 10
    rank = card_id % 10
    pts = ALL_CARD_POINTS[card_id]
    pts_str = f"({pts} pts)" if pts > 0 else "(0 pts)"
    color = SUIT_COLORS[suit]
    symbol = SUIT_SYMBOLS[suit]
    rank_name = RANK_NAMES[rank]
    suit_name = SUIT_NAMES[suit].split()[0]
    return f"[{color}]{rank_name} di {suit_name} {symbol}[/{color}] [bold]{pts_str}[/bold]"


def load_actor_model(model_path: str, device: torch.device) -> Optional[Actor]:
    """Load trained Actor model weights if available."""
    if not os.path.exists(model_path):
        console.print(f"[yellow][!] Model file '{model_path}' not found. Falling back to rule-based AI.[/yellow]")
        return None
    try:
        actor = Actor().to(device)
        actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        actor.eval()
        console.print(f"[green][+] Loaded trained AI policy from {model_path}[/green]")
        return actor
    except Exception as e:
        console.print(f"[red][!] Error loading model: {e}. Falling back to rule-based AI.[/red]")
        return None


def select_rule_based_action(env: BriscolaVectorEnv, player_idx: int) -> int:
    """Heuristic fallback when no trained model is available.
    
    Plays lowest non-trump card if possible, else lowest card.
    """
    hand = env.engine.hands[0, player_idx]
    trump_suit = env.engine.trump_suit[0]
    valid_slots = np.where(hand >= 0)[0]
    if len(valid_slots) == 0:
        return 0
        
    cards = hand[valid_slots]
    suits = ALL_CARD_SUITS[cards]
    pts = ALL_CARD_POINTS[cards]
    
    # Prefer playing non-trump card with 0 or fewest points
    is_non_trump = (suits != trump_suit)
    if np.any(is_non_trump):
        non_trump_slots = valid_slots[is_non_trump]
        non_trump_pts = pts[is_non_trump]
        best_idx = np.argmin(non_trump_pts)
        return int(non_trump_slots[best_idx])
    else:
        # Only trumps, play lowest point trump
        best_idx = np.argmin(pts)
        return int(valid_slots[best_idx])


def render_game_state(
    env: BriscolaVectorEnv,
    previous_trick: Optional[dict] = None,
    delay: float = 0.0,
) -> None:
    """Print the complete game state dashboard."""
    console.clear()
    
    trump_card_id = env.engine.trump_card[0]
    stock_count = env.engine.stock_ptr[0]
    t0_score = env.engine.scores[0, 0]
    t1_score = env.engine.scores[0, 1]
    trick_num = env.engine.trick_count[0] + 1
    
    # Header panel
    header_table = Table.grid(expand=True)
    header_table.add_column(justify="left", ratio=1)
    header_table.add_column(justify="center", ratio=2)
    header_table.add_column(justify="right", ratio=1)
    
    team0_str = f"[{PLAYER_COLORS[0]}]Team You & Partner[/]: [bold yellow]{t0_score}[/bold yellow] pts"
    team1_str = f"[{PLAYER_COLORS[1]}]Team Opponents[/]: [bold yellow]{t1_score}[/bold yellow] pts"
    stock_str = f"[bold]Deck Remaining[/bold]: {stock_count} cards"
    
    header_table.add_row(team0_str, stock_str, team1_str)
    
    trump_str = f"★ BRISCOLA: {format_card(trump_card_id)} ★"
    console.print(Panel(header_table, title=f"[bold]4-PLAYER BRISCOLA (Trick {trick_num}/10) | {trump_str}[/bold]", border_style="blue"))
    
    # Persistent Previous Trick panel (Mano Precedente)
    if previous_trick is not None:
        prev_table = Table(box=None, padding=(0, 2), show_header=False)
        prev_table.add_column("Key", justify="left", style="bold")
        prev_table.add_column("Val", justify="left")
        
        plays_str = "  |  ".join(
            f"[{PLAYER_COLORS[p]}]{PLAYER_NAMES[p].split()[0]}[/{PLAYER_COLORS[p]}]: {format_card(c)}"
            for p, c in previous_trick["plays"]
        )
        prev_table.add_row("Carte giocate:", plays_str)
        
        w_idx = previous_trick["winner"]
        w_name = PLAYER_NAMES[w_idx]
        w_color = PLAYER_COLORS[w_idx]
        pts = previous_trick["points"]
        team_label = "Tua Squadra" if w_idx in (0, 2) else "Avversari"
        prev_table.add_row("Presa vinta da:", f"[{w_color} bold]{w_name} ({team_label})[/{w_color} bold] con [yellow]+{pts} punti[/yellow]")
        
        # What the AI would have played in that trick for Player 0
        ai_card = previous_trick.get("ai_suggested")
        human_card = previous_trick.get("human_played")
        if ai_card is not None and human_card is not None:
            if ai_card == human_card:
                ai_eval = f"[bold green]✔ L'AI concorda![/] Nel tuo turno avrebbe giocato la stessa carta: {format_card(ai_card)}"
            else:
                ai_eval = f"[bold magenta]🤖 Scelta AI:[/] Nel tuo turno l'AI avrebbe giocato {format_card(ai_card)} [dim](tu hai giocato {format_card(human_card)})[/dim]"
            prev_table.add_row("Analisi AI:", ai_eval)
            
        console.print(Panel(
            prev_table,
            title=f"[bold yellow]📜 MANO PRECEDENTE (Presa #{previous_trick['trick_number']})[/bold yellow]",
            border_style="yellow"
        ))
    
    # Table of current trick (Mano Attuale)
    table_cards = Table(title="[bold underline]CARDS ON THE TABLE[/bold underline]", box=None, padding=(0, 2))
    table_cards.add_column("Order", justify="center")
    table_cards.add_column("Player", justify="left")
    table_cards.add_column("Card Played", justify="left")
    
    t_len = env.engine.trick_len[0]
    lead = env.engine.lead_player[0]
    
    if t_len == 0:
        table_cards.add_row("-", f"[{PLAYER_COLORS[lead]}]{PLAYER_NAMES[lead]}[/{PLAYER_COLORS[lead]}] leads the trick", "[dim]No cards played yet[/dim]")
    else:
        for i in range(t_len):
            p = env.engine.trick_players[0, i]
            c = env.engine.trick_cards[0, i]
            order_label = f"#{i+1}"
            table_cards.add_row(order_label, f"[{PLAYER_COLORS[p]}]{PLAYER_NAMES[p]}[/{PLAYER_COLORS[p]}]", format_card(c))
            
    console.print(table_cards)
    console.print("")


def play_match(model_path: str = "best_actor.pt", ai_delay: float = 0.6, pause_after_trick: bool = False) -> None:
    """Play a complete interactive match."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = load_actor_model(model_path, device)
    
    env = BriscolaVectorEnv(num_envs=1, seed=int(time.time()))
    obs, state, mask = env.reset()
    
    previous_trick: Optional[dict] = None
    curr_trick_plays: List[Tuple[int, int]] = []
    curr_human_played: Optional[int] = None
    curr_ai_suggested: Optional[int] = None
    
    console.print("[bold green]Game ready! Press Enter to start...[/bold green]")
    input()
    
    while not env.engine.dones[0]:
        curr_p = env.engine.get_current_player()[0]
        render_game_state(env, previous_trick=previous_trick)
        
        # Human turn (Seat 0)
        if curr_p == 0:
            hand = env.engine.hands[0, 0]
            valid_slots = [i for i in range(3) if hand[i] >= 0]
            
            # Query AI model to see what it would play for Player 0 in this state
            obs_t = torch.from_numpy(obs).to(device)
            mask_t = torch.from_numpy(mask).to(device)
            if actor is not None:
                with torch.no_grad():
                    ai_act_t, _ = actor.get_action(obs_t, mask_t, deterministic=True)
                    ai_slot = int(ai_act_t.item())
            else:
                ai_slot = select_rule_based_action(env, 0)
            curr_ai_suggested = int(hand[ai_slot])
            
            console.print("[bold yellow]YOUR HAND:[/bold yellow]")
            for slot in valid_slots:
                console.print(f"  [[bold green]{slot + 1}[/bold green]] {format_card(hand[slot])}")
                
            valid_choices = [str(s + 1) for s in valid_slots]
            choice = Prompt.ask(
                f"\nChoose card to play",
                choices=valid_choices,
                default=valid_choices[0]
            )
            action = int(choice) - 1
            card_played = int(hand[action])
            curr_human_played = card_played
            console.print(f"[bold green]You played:[/] {format_card(card_played)}")
            
        else:
            # AI turn (Seat 1, 2, or 3)
            time.sleep(ai_delay)
            p_name = PLAYER_NAMES[curr_p]
            p_color = PLAYER_COLORS[curr_p]
            hand = env.engine.hands[0, curr_p]
            
            if actor is not None:
                obs_t = torch.from_numpy(obs).to(device)
                mask_t = torch.from_numpy(mask).to(device)
                with torch.no_grad():
                    action_t, _ = actor.get_action(obs_t, mask_t, deterministic=True)
                    action = int(action_t.item())
            else:
                action = select_rule_based_action(env, curr_p)
                
            card_played = int(hand[action])
            console.print(f"[{p_color}]{p_name} plays:[/{p_color}] {format_card(card_played)}")
            time.sleep(ai_delay * 0.8)

        # Record card played in current trick
        curr_trick_plays.append((curr_p, card_played))

        # Execute action
        actions_arr = np.array([action], dtype=np.int8)
        rewards, dones, trick_completed = env.engine.play_card(actions_arr)
        obs, state, mask = env.get_observations()
        
        # Check if trick ended
        if trick_completed[0]:
            winner = int(env.engine.last_trick_winner[0])
            pts = int(env.engine.last_trick_points[0])
            w_name = PLAYER_NAMES[winner]
            w_color = PLAYER_COLORS[winner]
            team_label = "Your Team" if winner in (0, 2) else "Opponent Team"
            
            # Save into previous_trick record
            previous_trick = {
                "trick_number": int(env.engine.trick_count[0]),
                "plays": list(curr_trick_plays),
                "winner": winner,
                "points": pts,
                "human_played": curr_human_played,
                "ai_suggested": curr_ai_suggested,
            }
            curr_trick_plays = []
            
            render_game_state(env, previous_trick=previous_trick)
            
            console.print(Panel(
                f"[{w_color} bold]Trick won by {w_name} ({team_label})! [yellow]+{pts} points[/yellow][/{w_color} bold]",
                border_style="yellow"
            ))
            
            if pause_after_trick:
                Prompt.ask("[dim]Premi Invio per continuare alla mano successiva...[/dim]", default="")
            else:
                time.sleep(ai_delay * 2.0)

    # Game finished! Final summary
    render_game_state(env, previous_trick=previous_trick)
    t0_score = env.engine.scores[0, 0]
    t1_score = env.engine.scores[0, 1]
    
    summary_table = Table(title="[bold underline]FINAL MATCH RESULT[/bold underline]", box=None)
    summary_table.add_column("Team", justify="left")
    summary_table.add_column("Final Score", justify="center")
    summary_table.add_column("Result", justify="right")
    
    if t0_score > 60:
        res0 = "[bold green]WINNER 🏆[/bold green]"
        res1 = "[dim]DEFEATED[/dim]"
    elif t0_score < 60:
        res0 = "[bold red]DEFEATED[/bold red]"
        res1 = "[bold green]WINNER 🏆[/bold green]"
    else:
        res0 = "[bold yellow]DRAW[/bold yellow]"
        res1 = "[bold yellow]DRAW[/bold yellow]"
        
    summary_table.add_row("Team You & Partner AI", f"[bold yellow]{t0_score}[/bold yellow] / 120", res0)
    summary_table.add_row("Team Opponent AI Bots", f"[bold yellow]{t1_score}[/bold yellow] / 120", res1)
    
    console.print("")
    console.print(Panel(summary_table, border_style="green" if t0_score > 60 else "red"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 4-Player Briscola against/with AI")
    parser.add_argument("--model", type=str, default="best_actor.pt", help="Path to trained actor model checkpoint")
    parser.add_argument("--delay", type=float, default=0.6, help="AI play animation delay in seconds (default: 0.6)")
    parser.add_argument("--pause", action="store_true", help="Pause and wait for Enter key after each trick")
    args = parser.parse_args()
    
    while True:
        play_match(model_path=args.model, ai_delay=args.delay, pause_after_trick=args.pause)
        play_again = Prompt.ask("\nPlay another game?", choices=["y", "n"], default="y")
        if play_again.lower() != "y":
            console.print("[cyan]Thanks for playing BriscolAI! Arrivederci![/cyan]")
            break


if __name__ == "__main__":
    main()
