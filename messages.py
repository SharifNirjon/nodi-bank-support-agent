"""Fixed replies that come from code, not from the model."""

VERIFY_FAILED = {
    "english": "I couldn't verify you with those details. Please check your account number and OTP, then send both again.",
    "bangla": "এই তথ্য দিয়ে আপনাকে যাচাই করা যায়নি। অ্যাকাউন্ট নম্বর ও ওটিপি মিলিয়ে দুটোই আবার পাঠান।",
    "banglish": "Ei tothyo diye apnake verify kora jayni. Account number ar OTP check kore duitai abar pathan.",
}
LOCKED = {
    "english": "For your security, I can't continue with verification. A human agent will take over.",
    "bangla": "নিরাপত্তার জন্য আমি যাচাই চালিয়ে যেতে পারছি না। একজন মানব প্রতিনিধি আপনাকে সাহায্য করবেন।",
    "banglish": "Nirapottar jonno ami verification chaliye jete parchi na. Ekjon human agent apnake shahajjo korben.",
}
HANDOFF = {
    "english": "I'm handing you over to a human agent, who will help you from here.",
    "bangla": "আমি আপনাকে একজন মানব প্রতিনিধির কাছে পাঠাচ্ছি। তিনি আপনাকে সাহায্য করবেন।",
    "banglish": "Ami apnake ekjon human agent-er kache pathacchi. Uni apnake shahajjo korben.",
}
CONFIRM_BLOCK = {
    "english": 'Shall I block your card? Reply "yes" to confirm. Anything else cancels.',
    "bangla": 'আপনার কার্ডটি ব্লক করব? নিশ্চিত করতে "হ্যাঁ" লিখুন। অন্য কিছু লিখলে বাতিল হবে।',
    "banglish": 'Apnar card block korbo? Confirm korte "ha" likhun. Onno kichu likhle cancel hobe.',
}
NOT_AVAILABLE = {
    "english": "Sorry, I don't have that information. Would you like me to connect you with a human agent?",
    "bangla": "দুঃখিত, এই তথ্যটি আমার কাছে নেই। আপনাকে একজন মানব প্রতিনিধির সঙ্গে যুক্ত করে দেব?",
    "banglish": "Dukkhito, ei tothyo amar kache nei. Apnake ekjon human agent-er shathe connect kore debo?",
}
CARD_BLOCKED = {
    "english": "Your card is blocked. Reference: {reference}",
    "bangla": "আপনার কার্ডটি ব্লক করা হয়েছে। রেফারেন্স: {reference}",
    "banglish": "Apnar card block kora hoyeche. Reference: {reference}",
}
