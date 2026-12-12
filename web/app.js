// app.js - Frontend client for BriscolAI Web GUI

let gameState = null;
let isMyTurn = false;

// DOM Elements
const scoreT0 = document.getElementById("score-t0");
const scoreT1 = document.getElementById("score-t1");
const stockCount = document.getElementById("stock-count");
const stockBadge = document.getElementById("stock-badge");
const trumpImg = document.getElementById("trump-card-img");
const humanHand = document.getElementById("human-hand");
const prevTrickContent = document.getElementById("prev-trick-content");
const aiCoachContent = document.getElementById("ai-coach-content");
const yourStatus = document.getElementById("your-status");
const trickBanner = document.getElementById("trick-banner");
const modal = document.getElementById("game-over-modal");
const btnNewGame = document.getElementById("btn-new-game");
const btnRestart = document.getElementById("modal-btn-restart");

// Fetch current game state
async function fetchState() {
  try {
    const res = await fetch("/api/state");
    const data = await res.json();
    gameState = data;
    render();
  } catch (err) {
    console.error("Error fetching state:", err);
  }
}

// Play card action
async function playCard(slotIndex) {
  if (!isMyTurn) return;
  isMyTurn = false;
  yourStatus.textContent = "Elaborazione giocata...";

  try {
    const res = await fetch("/api/play", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: slotIndex }),
    });
    const data = await res.json();
    gameState = data;
    render();
  } catch (err) {
    console.error("Error playing card:", err);
    isMyTurn = true;
  }
}

// Reset match
async function resetGame() {
  try {
    modal.style.display = "none";
    const res = await fetch("/api/reset", { method: "POST" });
    const data = await res.json();
    gameState = data;
    render();
  } catch (err) {
    console.error("Error resetting game:", err);
  }
}

// Render the UI
function render() {
  if (!gameState) return;

  // 1. Scores & Deck
  scoreT0.textContent = gameState.score_team0;
  scoreT1.textContent = gameState.score_team1;
  stockCount.textContent = gameState.stock_len;
  stockBadge.textContent = gameState.stock_len;

  // 2. Trump Card
  if (gameState.trump_card >= 0) {
    trumpImg.src = `/assets/cards/card_${gameState.trump_card}.png`;
    trumpImg.style.display = "block";
  } else {
    trumpImg.style.display = "none";
  }

  // 3. Active Turn Indicators
  const currP = gameState.current_player;
  for (let i = 0; i < 4; i++) {
    const badge = document.querySelector(`#seat-${i} .seat-badge`);
    if (badge) {
      if (currP === i && !gameState.game_over) {
        badge.classList.add("active-turn");
      } else {
        badge.classList.remove("active-turn");
      }
    }
  }

  // 4. Center Trick Table
  for (let p = 0; p < 4; p++) {
    const slot = document.getElementById(`slot-${p}`);
    const cardId = gameState.trick_table[p];
    if (cardId !== undefined && cardId >= 0) {
      slot.innerHTML = `<img src="/assets/cards/card_${cardId}.png" alt="Card">`;
    } else {
      const names = ["Tu", "Est", "Nord", "Ovest"];
      slot.innerHTML = `<span class="slot-placeholder">${names[p]}</span>`;
    }
  }

  // 5. Human Hand
  humanHand.innerHTML = "";
  isMyTurn = (currP === 0 && !gameState.game_over);

  if (isMyTurn) {
    yourStatus.textContent = "Tocca a te! Clicca una carta";
    yourStatus.style.color = "#2ecc71";
  } else {
    yourStatus.textContent = gameState.game_over ? "Partita finita" : "In attesa degli altri giocatori...";
    yourStatus.style.color = "#95a5a6";
  }

  const handCards = gameState.human_hand || [];
  handCards.forEach((cardId, slot) => {
    if (cardId >= 0) {
      const img = document.createElement("img");
      img.src = `/assets/cards/card_${cardId}.png`;
      img.className = "playable-card";
      img.alt = `Card ${cardId}`;

      // Highlight if recommended by AI
      if (gameState.ai_recommendation === cardId) {
        img.classList.add("recommended-by-ai");
        img.title = "Consigliata dall'AI Partner!";
      }

      if (isMyTurn) {
        img.addEventListener("click", () => playCard(slot));
      } else {
        img.style.cursor = "default";
        img.style.opacity = "0.85";
      }

      humanHand.appendChild(img);
    }
  });

  // 6. Previous Trick Panel
  if (gameState.prev_trick && gameState.prev_trick.cards) {
    const pNames = ["Tu", "AI Opponent 1", "AI Partner", "AI Opponent 2"];
    const playsHtml = gameState.prev_trick.cards
      .map(item => `<strong>${pNames[item.player]}:</strong> ${item.card_name}`)
      .join(" &nbsp;|&nbsp; ");
    
    const wName = pNames[gameState.prev_trick.winner];
    const pts = gameState.prev_trick.points;
    const wTeam = gameState.prev_trick.winner % 2 === 0 ? "Tua Squadra" : "Avversari";

    prevTrickContent.innerHTML = `
      <div>${playsHtml}</div>
      <div style="margin-top: 4px; color: #f1c40f;">
        🏆 Presa vinta da <strong>${wName}</strong> (${wTeam}) con <strong>+${pts} punti</strong>
      </div>
    `;
  } else {
    prevTrickContent.innerHTML = `<span class="dim-text">Nessuna mano giocata finora</span>`;
  }

  // 7. AI Coach Section
  if (gameState.prev_trick && gameState.prev_trick.ai_suggested_card_name) {
    const aiCard = gameState.prev_trick.ai_suggested_card_name;
    const humCard = gameState.prev_trick.human_played_name;
    
    if (aiCard === humCard) {
      aiCoachContent.innerHTML = `
        <div style="color: #2ecc71;"><strong>✔ L'AI concorda con te!</strong></div>
        <div>Ha valutato che <strong>${aiCard}</strong> fosse la giocata ottimale.</div>
      `;
    } else {
      aiCoachContent.innerHTML = `
        <div style="color: #e67e22;"><strong>🤖 Consiglio AI per la tua mossa:</strong></div>
        <div>Avrebbe giocato <strong>${aiCard}</strong> (tu hai giocato <em>${humCard}</em>).</div>
      `;
    }
  } else if (gameState.ai_recommendation_name && isMyTurn) {
    aiCoachContent.innerHTML = `
      <div style="color: #9b59b6;"><strong>★ Suggerimento in tempo reale:</strong></div>
      <div>L'AI consiglia di giocare: <strong>${gameState.ai_recommendation_name}</strong></div>
    `;
  }

  // 8. Game Over Modal
  if (gameState.game_over) {
    const t0 = gameState.score_team0;
    const t1 = gameState.score_team1;
    const title = document.getElementById("modal-title");
    const desc = document.getElementById("modal-desc");
    document.getElementById("m-score-t0").textContent = t0;
    document.getElementById("m-score-t1").textContent = t1;

    if (t0 > 60) {
      title.textContent = "VITTORIA! 🏆";
      title.style.color = "#2ecc71";
      desc.textContent = "Tu e il tuo partner AI avete vinto la partita!";
    } else if (t0 < 60) {
      title.textContent = "SCONFITTA 😔";
      title.style.color = "#e74c3c";
      desc.textContent = "Gli avversari hanno vinto la partita.";
    } else {
      title.textContent = "PAREGGIO! ⚖️";
      title.style.color = "#f1c40f";
      desc.textContent = "La partita è finita 60 a 60.";
    }
    modal.style.display = "flex";
  }
}

// Event Listeners
btnNewGame.addEventListener("click", resetGame);
btnRestart.addEventListener("click", resetGame);

// Initial load
fetchState();
