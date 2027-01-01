"""Thirty-two pairs of wordings. Output a belongs to setting i, output b to j."""

STYLES = (
    (
        "When the {g} switch is at {i}, the indicator says {a}. At {j} it says {b}.",
        "The {g} panel says {a} for position {i}. Position {j} makes it say {b}.",
    ),
    (
        "A reading of {a} on a {g} unit means the switch is at {i}. A reading of {b} means it is at {j}.",
        "The {g} unit reports {i} as {a} and {j} as {b}.",
    ),
    (
        "To make the {g} display read {a}, turn the switch to {i}. For {b}, turn it to {j}.",
        "Moving a {g} switch from {i} to {j} changes the word on its display from {a} to {b}.",
    ),
    (
        "The labels printed beside {i} and {j} on the {g} display are {a} and {b}, respectively.",
        "On the {g} channel, a signal of {i} lights the word {a}, while {j} lights {b}.",
    ),
    (
        "For type {g}, the display changes from {a} to {b} when the setting changes from {i} to {j}.",
        "Two entries describe the {g} display. Setting {i} gives {a}. Setting {j} gives {b}.",
    ),
    (
        "Each {g} port reads {a} if its switch reads {i} and {b} if it reads {j}.",
        "To find a {g} reading, substitute {a} for {i} or {b} for {j}.",
    ),
    (
        "The word {a} tells the operator that the {g} switch is at {i}, and {b} tells them it is at {j}.",
        "A {g} panel controlled by {i} reports {a}. A panel of that type controlled by {j} reports {b}.",
    ),
    (
        "Look at the {g} switch. Should it be set to {i}, expect {a}. Should it be set to {j}, expect {b}.",
        "A {g} display associates {a} with input {i} and {b} with input {j}.",
    ),
    (
        "The {g} meter reports its input as a word. The word for {i} is {a} and the word for {j} is {b}.",
        "Type {g} reads {a} exactly when the input is {i}, and {b} exactly when it is {j}.",
    ),
    (
        "The {g} display uses two names, {a} for switch position {i} and {b} for position {j}.",
        "On every {g} unit the readings for {i} and {j} are, in sequence, {a} and {b}.",
    ),
    (
        "When testing a {g} unit at {i} we see {a}. Testing the same unit at {j} shows {b}.",
        "In type {g}, input {i} drives the display to {a}. Input {j} drives it to {b}.",
    ),
    (
        "For the {g} indicator, {i} selects the word {a}, whereas {j} selects the word {b}.",
        "Reading {a} from the panel of a {g} switch identifies position {i}. Reading {b} identifies {j}.",
    ),
    (
        "A {g} switch set at {i} displays {a}. Change its setting to {j} and the display becomes {b}.",
        "A {g} indicator has its {a} reading at setting {i} and its {b} reading at setting {j}.",
    ),
    (
        "In the {g} column of the chart, the row for {i} contains {a} and the row for {j} contains {b}.",
        "To display {a} on a type {g} module, choose {i}. To display {b}, choose {j}.",
    ),
    (
        "Input {i} to a switch marked {g} produces {a}. The response to {j} is {b}.",
        "For any switch marked {g}, {a} is the word for setting {i}, with {b} reserved for {j}.",
    ),
    (
        "On a {g} sensor read the pair of inputs {i} and {j} as the ordered pair of output words {a} and {b}.",
        "If the {g} input equals {i}, the output is {a}. Otherwise the input is {j} and the output is {b}.",
    ),
    (
        "A setting of {i} means {a} for the {g} display. The alternative setting of {j} means {b}.",
        "To check the {g} display, use the correspondence between {a} and setting {i} and between {b} and setting {j}.",
    ),
    (
        "For switches bearing the letter {g}, use the word {a} when reporting {i} and {b} when reporting {j}.",
        "On the {g} readout, {i} generates the text {a} and {j} generates {b}.",
    ),
    (
        "The {g} indicator shows {a} in position {i}. It switches to {b} in position {j}.",
        "An input to a {g} port has value {i} if the reading is {a}, or value {j} if the reading is {b}.",
    ),
    (
        "The {g} lookup table assigns {a} to the row indexed by {i} and {b} to the row indexed by {j}.",
        "With input {i} the {g} unit responds with {a}, but with {j} it responds with {b}.",
    ),
    (
        "The two possible {g} readings are {a} when the switch is at {i} and {b} when it is at {j}.",
        "At site type {g}, the operator sees {a} after entering {i} and {b} after entering {j}.",
    ),
    (
        "Choose {i} on a {g} switch to get the reading {a}. The reading for the other input, {j}, is {b}.",
        "For a port of type {g}, {a} signals input {i}. The word {b} signals input {j}.",
    ),
    (
        "Every type {g} display translates {i} into {a} and {j} into {b}.",
        "Each {g} display has a word for each setting. These words are {a} and {b} for {i} and {j}, respectively.",
    ),
    (
        "A {g} switch reports {a} in its {i} position and {b} in its {j} position.",
        "For the {g} display enter {i} to obtain the word {a}, or enter {j} to obtain {b}.",
    ),
    (
        "Consider a {g} indicator with input {i}. It shows {a}. With input {j} it shows {b}.",
        "When a unit of type {g} shows {a}, the switch setting is {i}. For {b}, the switch setting is {j}.",
    ),
    (
        "A {g} display uses the convention that {i} is written as {a} and {j} is written as {b}.",
        "On the {g} panel you will see {a} for switch value {i} or {b} for switch value {j}.",
    ),
    (
        "A {g} port given {i} displays {a}. The same port given {j} displays {b}.",
        "The {g} controller pairs the word {a} with position {i} and the word {b} with position {j}.",
    ),
    (
        "In the {g} display code, the word assigned to {i} is {a}. The word assigned to {j} is {b}.",
        "For {g} switches, the readings change from {a} at setting {i} to {b} at setting {j}.",
    ),
    (
        "The {g} readout translates the switch settings {i} and {j}, in that order, into {a} and {b}.",
        "The output of a {g} sensor becomes {a} in response to {i} and {b} in response to {j}.",
    ),
    (
        "If the input of a {g} device is {i}, its label is {a}. The label corresponding to {j} is {b}.",
        "In a device of type {g} the label {a} is used when the control is at {i}. At {j} the label is {b}.",
    ),
    (
        "Settings on type {g} switches can be identified from their displays. Seeing {a} means {i} and seeing {b} means {j}.",
        "A switch in the {g} family makes its display read {a} at {i} or {b} at {j}.",
    ),
    (
        "On the {g} device, moving the switch from {i} to {j} replaces the display word {a} with {b}.",
        "At a type {g} port use the following display convention. A value of {i} yields {a} and a value of {j} yields {b}.",
    ),
)
