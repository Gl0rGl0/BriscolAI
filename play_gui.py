"""play_gui.py - Web Graphical User Interface for 4-Player Briscola with Bresciane cards.

Features:
- Pure Python standard library HTTP server (zero heavy web dependencies).
- Serves the modern HTML5 card table with authentic Bresciane card assets.
- Automatically queries the trained PyTorch actor (best_actor.pt) for AI teammates and opponents.
- Supports real-time play, trick visualization, and AI coaching.
"""

import os
import sys
import json
import time
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Dict, Any, Optional, List

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import torch

from engine import BriscolaEngine, card_to_string
from environment import BriscolaVectorEnv
from models import Actor


class GameSession:
    """Manages a single interactive match between Human (Player 0) and 3 AI agents."""

    def __init__(self, model_path: str = "best_actor.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = self._load_model(model_path)
        self.env = BriscolaVectorEnv(num_envs=1, seed=int(time.time()))
        
        self.prev_trick: Optional[Dict[str, Any]] = None
        self.curr_trick_plays: List[Dict[str, Any]] = []
        self.curr_human_played_name: Optional[str] = None
        self.curr_ai_suggested_card: Optional[int] = None
        self.curr_ai_suggested_name: Optional[str] = None
        
        self.reset()

    def _load_model(self, path: str) -> Optional[Actor]:
        if os.path.exists(path):
            try:
                actor = Actor().to(self.device)
                actor.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
                actor.eval()
                print(f"[+] GUI loaded trained AI policy from: {path}")
                return actor
            except Exception as e:
                print(f"[!] Warning: Failed to load {path}: {e}")
        return None

    def reset(self) -> None:
        """Reset the match and run initial AI turns if Human does not lead."""
        self.env.reset()
        self.prev_trick = None
        self.curr_trick_plays = []
        self.curr_human_played_name = None
        self.curr_ai_suggested_card = None
        self.curr_ai_suggested_name = None
        
        # Advance game if human (Player 0) is not the first to play
        self._advance_ai_turns()

    def _advance_ai_turns(self) -> None:
        """Run turns for AI players until it is Human's turn (0) or game finishes."""
        while not self.env.engine.dones[0]:
            curr_p = int(self.env.engine.get_current_player()[0])
            if curr_p == 0:
                # Calculate AI recommendation for the human's current turn
                self._compute_ai_recommendation_for_human()
                break

            # AI Player turn (1, 2, or 3)
            hand = self.env.engine.hands[0, curr_p]
            obs, _, mask = self.env.get_observations()
            
            if self.actor is not None:
                obs_t = torch.from_numpy(obs).to(self.device)
                mask_t = torch.from_numpy(mask).to(self.device)
                with torch.no_grad():
                    action_t, _ = self.actor.get_action(obs_t, mask_t, deterministic=True)
                    action = int(action_t.item())
            else:
                valid_slots = np.where(hand >= 0)[0]
                action = int(valid_slots[0]) if len(valid_slots) > 0 else 0

            card_played = int(hand[action])
            self.curr_trick_plays.append({
                "player": curr_p,
                "card": card_played,
                "card_name": card_to_string(card_played),
            })

            # Execute card play
            actions_arr = np.array([action], dtype=np.int8)
            _, dones, trick_completed = self.env.engine.play_card(actions_arr)

            if trick_completed[0]:
                self._record_completed_trick()

    def _compute_ai_recommendation_for_human(self) -> None:
        """Evaluate actor network to suggest optimal card for human player."""
        hand = self.env.engine.hands[0, 0]
        obs, _, mask = self.env.get_observations()
        
        if self.actor is not None:
            obs_t = torch.from_numpy(obs).to(self.device)
            mask_t = torch.from_numpy(mask).to(self.device)
            with torch.no_grad():
                act_t, _ = self.actor.get_action(obs_t, mask_t, deterministic=True)
                ai_slot = int(act_t.item())
        else:
            valid = np.where(hand >= 0)[0]
            ai_slot = int(valid[0]) if len(valid) > 0 else 0

        self.curr_ai_suggested_card = int(hand[ai_slot])
        self.curr_ai_suggested_name = card_to_string(self.curr_ai_suggested_card)

    def play_human_card(self, slot_index: int) -> None:
        """Execute card play for Human player (Player 0) and advance following AI turns."""
        if self.env.engine.dones[0]:
            return
            
        curr_p = int(self.env.engine.get_current_player()[0])
        if curr_p != 0:
            return  # Not human turn

        hand = self.env.engine.hands[0, 0]
        if slot_index < 0 or slot_index >= 3 or hand[slot_index] < 0:
            return  # Invalid slot

        card_played = int(hand[slot_index])
        self.curr_human_played_name = card_to_string(card_played)
        self.curr_trick_plays.append({
            "player": 0,
            "card": card_played,
            "card_name": self.curr_human_played_name,
        })

        # Step card
        actions_arr = np.array([slot_index], dtype=np.int8)
        _, dones, trick_completed = self.env.engine.play_card(actions_arr)

        if trick_completed[0]:
            self._record_completed_trick()

        # Continue advancing AI players until human turn or end of game
        self._advance_ai_turns()

    def _record_completed_trick(self) -> None:
        """Save completed trick history for the dashboard."""
        winner = int(self.env.engine.last_trick_winner[0])
        pts = int(self.env.engine.last_trick_points[0])
        
        self.prev_trick = {
            "trick_number": int(self.env.engine.trick_count[0]),
            "cards": list(self.curr_trick_plays),
            "winner": winner,
            "points": pts,
            "human_played_name": self.curr_human_played_name,
            "ai_suggested_card_name": self.curr_ai_suggested_name,
        }
        self.curr_trick_plays = []
        self.curr_human_played_name = None
        self.curr_ai_suggested_card = None
        self.curr_ai_suggested_name = None

    def get_state_json(self) -> Dict[str, Any]:
        """Serialize current state into JSON-friendly dict for frontend."""
        t_cards = self.env.engine.trick_cards[0]
        t_players = self.env.engine.trick_players[0]
        t_len = int(self.env.engine.trick_len[0])
        
        trick_table: Dict[int, int] = {}
        for i in range(t_len):
            p = int(t_players[i])
            c = int(t_cards[i])
            trick_table[p] = c

        human_hand = [int(c) for c in self.env.engine.hands[0, 0] if c >= 0]
        
        return {
            "current_player": int(self.env.engine.get_current_player()[0]),
            "score_team0": int(self.env.engine.scores[0, 0]),
            "score_team1": int(self.env.engine.scores[0, 1]),
            "stock_len": int(self.env.engine.stock_ptr[0]),
            "trump_card": int(self.env.engine.trump_card[0]),
            "human_hand": human_hand,
            "trick_table": trick_table,
            "ai_recommendation": self.curr_ai_suggested_card,
            "ai_recommendation_name": self.curr_ai_suggested_name,
            "prev_trick": self.prev_trick,
            "game_over": bool(self.env.engine.dones[0]),
        }


# Global session instance
session = GameSession()


class BriscolaHTTPHandler(SimpleHTTPRequestHandler):
    """Custom HTTP handler serving web assets and REST API endpoints."""

    def translate_path(self, path: str) -> str:
        """Route /assets/... to repo assets and /... to web/."""
        clean_path = path.split("?")[0].split("#")[0]
        if clean_path.startswith("/assets/"):
            rel_path = clean_path.lstrip("/")
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)
        else:
            rel_path = clean_path.lstrip("/")
            if rel_path == "":
                rel_path = "index.html"
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", rel_path)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            self._send_json(session.get_state_json())
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path == "/api/play":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body.decode("utf-8"))
                action = int(data.get("action", 0))
                session.play_human_card(action)
            except Exception as e:
                print(f"[!] Error processing play: {e}")
            self._send_json(session.get_state_json())
            
        elif self.path == "/api/reset":
            session.reset()
            self._send_json(session.get_state_json())
        else:
            self.send_error(404, "Not Found")

    def _send_json(self, data: Dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy HTTP asset logs in console
        pass


def run_gui_server(port: int = 8000) -> None:
    server_address = ("", port)
    httpd = HTTPServer(server_address, BriscolaHTTPHandler)
    url = f"http://localhost:{port}"
    print(f"\n" + "=" * 70)
    print(f"🃏 BriscolAI Web GUI Server avviato con successo!")
    print(f"👉 Apri il browser all'indirizzo: {url}")
    print(f"   (Premi CTRL+C per arrestare il server)")
    print("=" * 70 + "\n")
    
    # Automatically open default browser
    webbrowser.open(url)
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[+] Server arrestato.")


if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    run_gui_server(port)
