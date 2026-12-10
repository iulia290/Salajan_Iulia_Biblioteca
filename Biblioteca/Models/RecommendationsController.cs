using Biblioteca.Models;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.ML;

public class RecommendationsController(
    LibraryContext db,
    PredictionEnginePool<BookRating, BookRatingPrediction> pool)
    : Controller
{
    public async Task<IActionResult> Index(int userId = 1)
    {
        if (userId <= 0)
            return BadRequest("ID-ul cititorului trebuie sa fie pozitiv.");

        // Cartile deja evaluate de cititor
        var seenBooks = await db.Rating.AsNoTracking()
            .Where(r => r.ReaderId == userId)
            .Select(r => r.BookID)
            .Distinct()
            .ToListAsync();

        // Cartile care au evaluari
        var knownBooks = await db.Rating.AsNoTracking()
            .Select(r => r.BookID)
            .Distinct()
            .ToListAsync();

        // Selectarea cartilor candidate
        var books = await db.Book.AsNoTracking()
            .Where(b => knownBooks.Contains(b.ID)
                     && !seenBooks.Contains(b.ID))
            .Select(b => new { b.ID, b.Title })
            .ToListAsync();

        var top = new List<Recommendation>();

        // Recomandari personalizate
        if (seenBooks.Count > 0)
        {
            top = books
                .Select(b => new
                {
                    b.ID,
                    b.Title,
                    Score = pool.Predict("BookRecommender",
                        new BookRating
                        {
                            UserId = userId,
                            BookId = b.ID
                        }).Score
                })
                .Where(r => float.IsFinite(r.Score))
                .OrderByDescending(r => r.Score)
                .ThenBy(r => r.ID)
                .Take(5)
                .Select(r => new Recommendation(
                    r.Title, r.Score))
                .ToList();
        }

        // Fallback pentru cititori fara predictii valide
        if (top.Count == 0)
        {
            var popularBooks = await db.Rating.AsNoTracking()
                .Where(r => !seenBooks.Contains(r.BookID))
                .GroupBy(r => r.BookID)
                .Where(g => g.Count() >= 5)
                .Select(g => new
                {
                    BookId = g.Key,
                    Average = g.Average(r => r.Stars)
                })
                .OrderByDescending(r => r.Average)
                .ThenBy(r => r.BookId)
                .ToListAsync();

            top = popularBooks
                .Join(books,
                    p => p.BookId,
                    b => b.ID,
                    (p, b) => new Recommendation(
                        b.Title, (float)p.Average))
                .Take(5)
                .ToList();
        }

        ViewBag.UserId = userId;
        return View(top);
    }
}