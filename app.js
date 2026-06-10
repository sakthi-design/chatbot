// BookBot Application State
let appState = {
    books: [],
    selectedGenres: [],
    selectedMoods: [],
    minRating: 4.0,
    limit: 6,
    userPrompt: "I want an immersive fantasy with found family, adventure, and emotional depth."
};

// Stop words list matching scikit-learn's default english stop words
const STOP_WORDS = new Set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
]);

// ----------------------------------------------------
// TF-IDF & Cosine Similarity Recommendation Engine
// ----------------------------------------------------

// Cleans and tokenizes text, generating unigrams and bigrams
function getTokens(text) {
    if (!text) return [];
    // Convert to lowercase, remove punctuation, split by word bounds
    const clean = text.toLowerCase().replace(/[^\w\s']/g, ' ');
    const rawTokens = clean.split(/\s+/).filter(t => t.length > 0);
    
    // Filter stop words
    const filtered = rawTokens.filter(token => !STOP_WORDS.has(token));
    
    // Generate unigrams and bigrams
    const tokens = [...filtered];
    for (let i = 0; i < filtered.length - 1; i++) {
        tokens.push(`${filtered[i]} ${filtered[i + 1]}`);
    }
    return tokens;
}

// Build TF-IDF vectors for the dataset
function buildModel(books) {
    const N = books.length;
    const documents = books.map(book => {
        const features = `${book.title} ${book.author} ${book.genre} ${book.mood} ${book.description}`;
        return {
            book: book,
            tokens: getTokens(features)
        };
    });

    // Compute Document Frequency (DF) for all terms
    const dfMap = {};
    documents.forEach(doc => {
        const uniqueTokens = new Set(doc.tokens);
        uniqueTokens.forEach(token => {
            dfMap[token] = (dfMap[token] || 0) + 1;
        });
    });

    // Compute Inverse Document Frequency (IDF) using scikit-learn standard formula: Math.log((1 + N) / (1 + df)) + 1
    const idfMap = {};
    for (const token in dfMap) {
        idfMap[token] = Math.log((1 + N) / (1 + dfMap[token])) + 1;
    }

    // Compute L2 normalized TF-IDF vector for each document
    const documentVectors = documents.map(doc => {
        // Compute TF (raw count term frequency)
        const tfMap = {};
        doc.tokens.forEach(token => {
            tfMap[token] = (tfMap[token] || 0) + 1;
        });

        // Compute un-normalized TF-IDF vector
        const vector = {};
        let sqSum = 0;
        for (const token in tfMap) {
            const idf = idfMap[token] || 0;
            vector[token] = tfMap[token] * idf;
            sqSum += vector[token] * vector[token];
        }

        // L2 Normalization factor
        const norm = Math.sqrt(sqSum) || 1;
        for (const token in vector) {
            vector[token] /= norm;
        }

        return {
            book: doc.book,
            vector: vector
        };
    });

    return { idfMap, documentVectors };
}

// Recommends books based on query, filters, and computed TF-IDF similarity
function getRecommendations(query, model, filters) {
    const { idfMap, documentVectors } = model;
    
    // Apply initial filters: Genre, Mood, and Minimum Rating
    const filteredDocs = documentVectors.filter(doc => {
        const b = doc.book;
        const matchesGenre = filters.genres.length === 0 || filters.genres.includes(b.genre);
        const matchesMood = filters.moods.length === 0 || filters.moods.includes(b.mood);
        const matchesRating = b.rating >= filters.minRating;
        return matchesGenre && matchesMood && matchesRating;
    });

    if (filteredDocs.length === 0) {
        return [];
    }

    // Tokenize query
    const queryTokens = getTokens(query);
    const queryTf = {};
    queryTokens.forEach(token => {
        queryTf[token] = (queryTf[token] || 0) + 1;
    });

    // Build query vector using the document corpus's IDF
    const queryVector = {};
    let querySqSum = 0;
    for (const token in queryTf) {
        if (idfMap[token]) {
            const idf = idfMap[token];
            queryVector[token] = queryTf[token] * idf;
            querySqSum += queryVector[token] * queryVector[token];
        }
    }

    // Normalize query vector
    const queryNorm = Math.sqrt(querySqSum) || 1;
    for (const token in queryVector) {
        queryVector[token] /= queryNorm;
    }

    // Compute Cosine Similarity (Dot product of normalized vectors)
    const results = filteredDocs.map(doc => {
        let similarity = 0;
        for (const token in queryVector) {
            if (doc.vector[token]) {
                similarity += queryVector[token] * doc.vector[token];
            }
        }
        return {
            ...doc.book,
            match_score: similarity
        };
    });

    // Sort by: match_score (descending), then rating (descending)
    results.sort((a, b) => {
        if (Math.abs(a.match_score - b.match_score) > 0.0001) {
            return b.match_score - a.match_score;
        }
        return b.rating - a.rating;
    });

    return results.slice(0, filters.limit);
}

// ----------------------------------------------------
// CSV Parser
// ----------------------------------------------------
function parseCSV(text) {
    const lines = text.split(/\r?\n/).filter(line => line.trim().length > 0);
    if (lines.length === 0) return [];
    
    // Parse headers
    const headers = lines[0].split(',').map(h => h.trim().toLowerCase());
    
    return lines.slice(1).map(line => {
        // Parse CSV columns properly (handling potential inner quotes if present)
        const row = [];
        let inQuotes = false;
        let currentValue = '';
        
        for (let i = 0; i < line.length; i++) {
            const char = line[i];
            if (char === '"') {
                inQuotes = !inQuotes;
            } else if (char === ',' && !inQuotes) {
                row.push(currentValue.trim());
                currentValue = '';
            } else {
                currentValue += char;
            }
        }
        row.push(currentValue.trim());

        const book = {};
        headers.forEach((header, index) => {
            book[header] = row[index] || '';
        });

        // Coerce types
        book.rating = parseFloat(book.rating) || 0;
        book.pages = parseInt(book.pages) || 0;
        return book;
    });
}

// ----------------------------------------------------
// UI Logic & Component Mounting
// ----------------------------------------------------
let tfidfModel = null;

async function initApp() {
    try {
        // Fetch books.csv from root directory
        const response = await fetch('books.csv');
        const csvText = await response.text();
        appState.books = parseCSV(csvText);

        // Precompute TF-IDF model
        tfidfModel = buildModel(appState.books);

        // Initialize Filter Elements & Dropdowns
        setupDropdown('genres', [...new Set(appState.books.map(b => b.genre))].sort());
        setupDropdown('moods', [...new Set(appState.books.map(b => b.mood))].sort());
        setupSliders();
        setupChatPanel();

        // Run initial recommendation
        runRecommendations();
    } catch (err) {
        console.error("Error loading application:", err);
    }
}

// Setup custom Select components matching Streamlit's multi-select behavior
function setupDropdown(type, options) {
    const btn = document.getElementById(`${type}-btn`);
    const dropdown = document.getElementById(`${type}-dropdown`);
    const tagsContainer = document.getElementById(`${type}-tags`);

    // Toggle dropdown visibility
    btn.addEventListener('click', (e) => {
        e.stopPropagation();
        btn.classList.toggle('active');
        dropdown.classList.toggle('show');
        
        // Close other dropdown
        const otherType = type === 'genres' ? 'moods' : 'genres';
        document.getElementById(`${otherType}-btn`).classList.remove('active');
        document.getElementById(`${otherType}-dropdown`).classList.remove('show');
    });

    // Populate dropdown options
    options.forEach(opt => {
        const el = document.createElement('div');
        el.className = 'dropdown-option';
        el.textContent = opt;
        el.dataset.value = opt;

        el.addEventListener('click', (e) => {
            e.stopPropagation();
            toggleFilterOption(type, opt, el);
        });

        dropdown.appendChild(el);
    });

    // Close dropdowns on document click
    document.addEventListener('click', () => {
        btn.classList.remove('active');
        dropdown.classList.remove('show');
    });
}

function toggleFilterOption(type, value, element) {
    const listName = type === 'genres' ? 'selectedGenres' : 'selectedMoods';
    const idx = appState[listName].indexOf(value);

    if (idx > -1) {
        appState[listName].splice(idx, 1);
        element.classList.remove('selected');
    } else {
        appState[listName].push(value);
        element.classList.add('selected');
    }

    renderTags(type);
    runRecommendations();
}

function renderTags(type) {
    const listName = type === 'genres' ? 'selectedGenres' : 'selectedMoods';
    const tagsContainer = document.getElementById(`${type}-tags`);
    const btn = document.getElementById(`${type}-btn`);
    
    tagsContainer.innerHTML = '';
    
    if (appState[listName].length === 0) {
        btn.textContent = `Select ${type.charAt(0).toUpperCase() + type.slice(1)}`;
    } else {
        btn.textContent = `${appState[listName].length} selected`;
        
        appState[listName].forEach(val => {
            const tag = document.createElement('span');
            tag.className = 'tag';
            tag.innerHTML = `${val} <span class="close-tag">&times;</span>`;
            
            tag.querySelector('.close-tag').addEventListener('click', (e) => {
                e.stopPropagation();
                // Find matching option element and toggle it
                const optionEl = document.querySelector(`#${type}-dropdown [data-value="${val}"]`);
                toggleFilterOption(type, val, optionEl);
            });
            
            tagsContainer.appendChild(tag);
        });
    }
}

function setupSliders() {
    const ratingSlider = document.getElementById('rating-slider');
    const ratingVal = document.getElementById('rating-val');
    const limitSlider = document.getElementById('limit-slider');
    const limitVal = document.getElementById('limit-val');

    ratingSlider.addEventListener('input', (e) => {
        appState.minRating = parseFloat(e.target.value);
        ratingVal.textContent = appState.minRating.toFixed(1);
        runRecommendations();
    });

    limitSlider.addEventListener('input', (e) => {
        appState.limit = parseInt(e.target.value);
        limitVal.textContent = appState.limit;
        runRecommendations();
    });
}

function setupChatPanel() {
    const promptInput = document.getElementById('user-prompt');
    const findBtn = document.getElementById('find-btn');

    promptInput.addEventListener('input', (e) => {
        appState.userPrompt = e.target.value;
    });

    findBtn.addEventListener('click', () => {
        runRecommendations();
    });
}

// Runs recommendations and updates DOM cards grid
function runRecommendations() {
    const grid = document.getElementById('results-grid');
    const noResultsMsg = document.getElementById('no-results-msg');
    const loadingState = document.getElementById('loading-state');

    // Show loading
    loadingState.style.display = 'block';
    noResultsMsg.style.display = 'none';
    
    // Clear old cards (except state alerts)
    const cards = grid.querySelectorAll('.book-card');
    cards.forEach(c => c.remove());

    if (!tfidfModel) return;

    const filters = {
        genres: appState.selectedGenres,
        moods: appState.selectedMoods,
        minRating: appState.minRating,
        limit: appState.limit
    };

    // Calculate recommendations
    const results = getRecommendations(appState.userPrompt, tfidfModel, filters);
    
    loadingState.style.display = 'none';

    if (results.length === 0) {
        noResultsMsg.style.display = 'block';
    } else {
        noResultsMsg.style.display = 'none';
        
        results.forEach((book, index) => {
            const score = Math.round(book.match_score * 100);
            const card = document.createElement('div');
            card.className = 'book-card';
            card.style.animationDelay = `${index * 0.05}s`;
            
            card.innerHTML = `
                <div>
                    <div class="book-topline">
                        <span class="book-genre">${book.genre}</span>
                        <strong class="book-rating">${book.rating.toFixed(1)}/5</strong>
                    </div>
                    <h4>${book.title}</h4>
                    <p class="book-author">by ${book.author}</p>
                    <p class="book-description">${book.description}</p>
                </div>
                <div class="book-meta">
                    <span>${book.mood}</span>
                    <span>${book.pages} pages</span>
                    <span class="match-tag">${score}% match</span>
                </div>
            `;
            
            grid.appendChild(card);
        });
    }
}

// Launch the app
window.addEventListener('DOMContentLoaded', initApp);
