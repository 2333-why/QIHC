"""Prewritten pairs of instructions. The first state is at i, the second at j."""

STYLES = (
    (
        "On a {g} switch, select {i} for {a} or {j} for {b}.",
        "The two readings of type {g} are {a} at {i} and {b} at {j}.",
    ),
    (
        "A {g} display reads {a} unless the switch is at {j}. At {j} it reads {b}.",
        "Set a type {g} switch to {i} and it will say {a}. The other setting gives {b}.",
    ),
    (
        "The {g} instructions say to use {i} to obtain {a} and {j} to obtain {b}.",
        "Each {g} indicator can show {a} or {b}, corresponding to settings {i} and {j} in that order.",
    ),
    (
        "Type {g} maps the settings {i} and {j} to {a} and {b}, respectively.",
        "At {i} a {g} device registers {a}. Change the setting to {j} and it registers {b}.",
    ),
    (
        "To make {g} show {a}, choose {i}. To make it show {b}, choose {j}.",
        "For a {g} indicator the reading is {a} at {i} but switches to {b} at {j}.",
    ),
    (
        "Whenever a switch of type {g} is at {i}, the display says {a}. In all other cases it says {b}.",
        "Consider a {g} panel in position {j}. Moving to {i} gives {a}. Moving back to {j} gives {b}.",
    ),
    (
        "Read the {g} setting {i} as {a} and the setting {j} as {b}.",
        "Type {g} has just two possibilities, namely {a} for position {i} and {b} for position {j}.",
    ),
    (
        "For a switch of type {g}, a reading of {a} indicates {i}, while a reading of {b} indicates {j}.",
        "The label on {g} changes from {a} to {b} when the switch moves from {i} to {j}.",
    ),
    (
        "If {g} is not set to {j}, it shows {a}. If set to {j}, it shows {b}.",
        "A {g} switch at {i} reports {a} instead of the {b} it reports at {j}.",
    ),
    (
        "Suppose the setting for {g} is {i}. Its display is then {a}. With the opposite setting it is {b}.",
        "The legend for {g} assigns {a} to {i} but {b} to {j}.",
    ),
    (
        "Devices marked {g} use this convention. Setting {i} produces {a}. Setting {j} produces {b}.",
        "On {g} devices the state for {i} is called {a} and the state for {j} is called {b}.",
    ),
    (
        "Picture a type {g} unit at {i} showing {a}. Setting it to {j} would show {b}.",
        "Under the {g} convention, {a} and {b} are the outputs for inputs {i} and {j}, respectively.",
    ),
    (
        "Look at a switch marked {g}. It shows {a} precisely when set to {i} and {b} precisely when set to {j}.",
        "For {g}, choose between {a} and {b} by using {i} for the former and {j} for the latter.",
    ),
    (
        "A {g} site displays {a} if its setting is {i}. Failing that, the display is {b}.",
        "To read a {g} site, translate {i} into {a}. Translate {j} into {b}.",
    ),
    (
        "By the rule for {g}, {i} yields {a}, whereas {j} yields {b}.",
        "There are two settings for a switch of type {g}. The one labeled {i} gives {a}, the other labeled {j} gives {b}.",
    ),
    (
        "When the {g} switch leaves {j} for {i}, the new state is {a}. Going back restores {b}.",
        "A display marked {g} will say {a} at {i}. It will say {b} at {j}.",
    ),
    (
        "For group {g}, not choosing {j} makes the output {a}. Choosing {j} makes it {b}.",
        "The {g} display can be either {a} or {b}. Choose {i} to see the first and {j} to see the second.",
    ),
    (
        "On type {g} the setting that gives {a} is {i}. The setting that gives {b} is {j}.",
        "A site marked {g} reports {a} for any setting except {j}, at which it reports {b}.",
    ),
    (
        "The {g} code pairs {i} with {a} and pairs {j} with {b}.",
        "If a switch marked {g} reads {a} then it is at {i}. If it reads {b} then it is at {j}.",
    ),
    (
        "A type {g} switch uses {a} to signal that it is at {i}, and {b} to signal that it is at {j}.",
        "With a {g} switch, the way to obtain {a} is to select {i}. Select {j} for {b} instead.",
    ),
    (
        "For the two {g} settings, {i} followed by {j}, the display sequence is {a} followed by {b}.",
        "A switch in class {g} shows {a} whenever it is not at {j} and {b} whenever it is.",
    ),
    (
        "Consider a {g} switch. At position {i} it displays {a}. At the remaining position it displays {b}.",
        "Use the following lookup for group {g}. The entry for {i} reads {a}. The entry for {j} reads {b}.",
    ),
    (
        "Assign to type {g} the output {a} for setting {i} and the output {b} for setting {j}.",
        "With {g} set to {i} the display reads {a}. The opposite setting results in {b}.",
    ),
    (
        "For {g} the two possible outputs, {a} and {b}, indicate settings {i} and {j} in that order.",
        "Given a switch of type {g}, take its display to be {a} at {i}. At {j} take it to be {b}.",
    ),
)
