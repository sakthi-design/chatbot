# BookBot Recommender (Vercel Static Version)

A polished, fast, and client-side book recommendation web application. It uses a custom TF-IDF and cosine-similarity ranking engine written in JavaScript to provide instant book recommendations directly in the browser.

## Features

- **Instant client-side recommendations**: No backend server delays or API cold starts.
- **Tuning Filters**: Dynamic sidebar filters for genres, moods, rating limits, and recommendation count.
- **Premium Interface**: Responsive single-page design with custom select components, HSL color scheme, and smooth entry animations.
- **Easy Extension**: Powered by a simple local `books.csv` dataset.
- **Vercel Native**: 100% static, making it perfect to deploy to Vercel for free.

## Setup & Local Run

To test the application locally, you can serve the directory using any HTTP server:

```bash
# Using Python
python -m http.server 8000

# Or using Node.js / npm
npx serve -l 8000
```

Once running, open **http://localhost:8000** in your browser.

## Vercel Deployment

Since the application is static, you can deploy it to Vercel with zero configuration:
1. Link your repository to **Vercel**.
2. Vercel will automatically detect the static project and deploy it instantly.
3. Alternatively, run the `vercel` CLI command in this folder.

## Add More Books

Simply edit `books.csv` and add rows matching:
```text
title,author,genre,mood,rating,pages,description
```
The client-side search engine will automatically incorporate the new titles upon reloading the page.
